"""Install a direct-MLP predictor in the historical native32 rollout engine.

The original KCF CUDA sources are the templates: the candidate-to-block mapping,
512-thread blocks, sequential horizon loop, GEMV reductions, LN/ELU arithmetic,
cooperative committed-prefix launch, CUDA stream, and FFI stay the same. Only
the model's input/output dimensions, parameters, and prediction equations change.
Generated source and a template-diff audit are frozen before measurements.
"""
from pathlib import Path
import difflib
import hashlib
import json
import textwrap


def replace(text, before, after, count=1):
    if text.count(before) != count:
        raise RuntimeError(f"Unexpected native template: {before[:90]}")
    return text.replace(before, after)


def install(snapshot):
    package = Path(snapshot) / "deploy_robot/kcf_mpc/mpc"
    original = package / "native"
    target = package / "mlp_native"
    target.mkdir()
    (target / "__init__.py").write_text("")
    sources = {name: (original / name).read_text() for name in
               ("rollout.cu", "batch.cu", "rollout_ffi.cc", "runtime.py")}

    # The same affine/LN/ELU primitives, specialized to 106 -> 512^3 -> 103.
    kernel = sources["rollout.cu"]
    helpers = kernel[kernel.index("// The same two descending"):kernel.index('extern "C" __global__')]
    helpers = helpers.replace("layer == 0 ? 103 : 512", "layer == 0 ? 106 : 512")
    helpers = helpers.replace("layer == 3 ? 153 : 512", "layer == 3 ? 103 : 512")
    helpers = helpers.replace("layer == 0 ? 104 : 520", "layer == 0 ? 112 : 520")
    header = '''// Direct MLP specialization of the original native32 engine.
#include <cooperative_groups.h>
namespace cg = cooperative_groups;
__device__ __forceinline__ float LoadCachedWeight(const float* pointer) { return *pointer; }
constexpr int kBlocks = 32, kThreads = 512, kWarps = kThreads / 32;
constexpr int kHiddenRows = 512 / kBlocks, kFinalRows = (103 + kBlocks - 1) / kBlocks;
constexpr int kHiddenLanes = kThreads / kHiddenRows;
__device__ __constant__ int kWeight[4] = {0, 54272, 316416, 578560};
__device__ __constant__ int kBias[4] = {631296, 631808, 632320, 632832};
__device__ __constant__ int kGamma[3] = {632935, 633959, 634983};
__device__ __constant__ int kBeta[3] = {633447, 634471, 635495};
constexpr int kMean = 636007, kScale = 636110;
constexpr int kInputMean = 636213, kInputScale = 636216, kEpsilon = 636219;
__device__ __constant__ int kCached[4] = {
  0, kHiddenRows * 112, kHiddenRows * 112 + kHiddenRows * 520,
  kHiddenRows * 112 + 2 * kHiddenRows * 520};
constexpr int kCachedFloats = kHiddenRows * 112 + 2 * kHiddenRows * 520 + kFinalRows * 520;
// Retain the historical cooperative launch's 85,792-byte allocation.
static_assert((kCachedFloats + 512 + 2 * kWarps) * 4 <= 85792);
'''
    forward = '''
extern "C" __global__ void mlp_rollout_forward_kernel(
    const float* initial, const float* controls, const float* parameters,
    float* states, float* workspace, int horizon, float dt, float balance) {
  extern __shared__ float shared[];
  float* activation = shared + kCachedFloats;
  float* temporary = activation + 512;
  CacheWeights(parameters, shared);
  cg::grid_group grid = cg::this_grid();
  int global_thread = blockIdx.x * kThreads + threadIdx.x;
  for (int step = 0; step < horizon; ++step) {
    const float* previous = step ? states + (step - 1) * 103 : initial;
    float* preactivation = workspace + step * 1536;
    for (int i = threadIdx.x; i < 103; i += kThreads)
      activation[i] = (previous[i] - parameters[kMean + i]) / parameters[kScale + i];
    if (threadIdx.x < 3)
      activation[103 + threadIdx.x] = (controls[step * 3 + threadIdx.x]
        - parameters[kInputMean + threadIdx.x]) / parameters[kInputScale + threadIdx.x];
    __syncthreads();
    GemvForward(shared, activation, parameters, 0, preactivation);
    grid.sync();
    for (int layer = 0; layer < 3; ++layer) {
      NormEluForward(preactivation + layer * 512, parameters, layer, activation, temporary);
      GemvForward(shared, activation, parameters, layer + 1,
        layer == 2 ? states + step * 103 : preactivation + (layer + 1) * 512);
      grid.sync();
    }
    if (global_thread < 103)
      states[step * 103 + global_thread] = states[step * 103 + global_thread]
        * parameters[kScale + global_thread] + parameters[kMean + global_thread];
    grid.sync();
  }
}
#include "batch.cu"
'''
    generated = {"rollout.cu": header + helpers + forward}
    batch = sources["batch.cu"]
    primitive = batch[:batch.index('extern "C" __global__')]
    primitive = primitive.replace("layer == 0 ? 103 : 512", "layer == 0 ? 106 : 512")
    primitive = primitive.replace("layer == 3 ? 153 : 512", "layer == 3 ? 103 : 512")
    generated["batch.cu"] = primitive + '''extern "C" __global__ void mlp_rollout_batch_kernel(
    const float* initials, const float* all_controls, const float* parameters,
    float* all_states, int horizon, float dt, float balance) {
  __shared__ float activation[512], preactivation[512], raw[103];
  __shared__ float temporary[32];
  const float* initial = initials + blockIdx.x * 103;
  const float* controls = all_controls + blockIdx.x * horizon * 3;
  float* states = all_states + blockIdx.x * horizon * 103;
  for (int step = 0; step < horizon; ++step) {
    const float* previous = step ? states + (step - 1) * 103 : initial;
    if (threadIdx.x < 103)
      activation[threadIdx.x] = (previous[threadIdx.x] - parameters[kMean + threadIdx.x])
        / parameters[kScale + threadIdx.x];
    if (threadIdx.x < 3)
      activation[103 + threadIdx.x] = (controls[step * 3 + threadIdx.x]
        - parameters[kInputMean + threadIdx.x]) / parameters[kInputScale + threadIdx.x];
    __syncthreads();
    BatchGemv(activation, parameters, 0, preactivation);
    for (int layer = 0; layer < 3; ++layer) {
      NormEluForward(preactivation, parameters, layer, activation, temporary);
      BatchGemv(activation, parameters, layer + 1, layer == 2 ? raw : preactivation);
    }
    if (threadIdx.x < 103)
      states[step * 103 + threadIdx.x] = raw[threadIdx.x]
        * parameters[kScale + threadIdx.x] + parameters[kMean + threadIdx.x];
    __syncthreads();
  }
}
'''

    ffi = sources["rollout_ffi.cc"].replace("kcf_rollout_", "mlp_rollout_")
    ffi = replace(ffi, "kParameters = 660330", "kParameters = 636222")
    ffi = replace(ffi, "matrices.dimensions().size() != 3 || matrices.dimensions()[1] != 103 ||\n      matrices.dimensions()[2] != 256", "matrices.dimensions().size() != 2 || matrices.dimensions()[1] != 3")
    ffi = replace(ffi, "dims.size() != 4", "dims.size() != 3")
    ffi = replace(ffi, "dims[2] != 103 || dims[3] != 256", "dims[2] != 3")
    generated["rollout_ffi.cc"] = ffi

    runtime = sources["runtime.py"].replace("kcf_rollout_", "mlp_rollout_")
    runtime = replace(runtime, "PARAM_FLOATS, FORWARD_WORK_PER_STEP = 660330, 1895", "PARAM_FLOATS, FORWARD_WORK_PER_STEP = 636222, 1895")
    runtime = replace(runtime, "SOURCE_NAMES = ('rollout.cu', 'batch.cu', 'rollout_ffi.cc', 'projection.cuh',\n                'projection_rounding.cuh', 'runtime.py')", "SOURCE_NAMES = ('rollout.cu', 'batch.cu', 'rollout_ffi.cc', 'runtime.py')")
    runtime = runtime.replace("model.lifting_network.learned_features.network", "model.network.network")
    runtime = runtime.replace("[103, 512, 512, 512]", "[106, 512, 512, 512]")
    runtime = runtime.replace("[512, 512, 512, 153]", "[512, 512, 512, 103]")
    runtime = replace(runtime, "[model.normalizer.state_mean, model.normalizer.state_scale]", "[model.normalizer.state_mean, model.normalizer.state_scale,\n                model.normalizer.input_mean, model.normalizer.input_scale]")
    runtime = runtime.replace("float(model.projection_balance)", "1.0")
    runtime = replace(runtime, "((0, 103, 512), (52736, 512, 512),\n                                        (314880, 512, 512), (577024, 512, 153))", "((0, 106, 512), (54272, 512, 512),\n                                        (316416, 512, 512), (578560, 512, 103))")
    runtime = runtime.replace("len(matrices.shape) != 3", "len(matrices.shape) != 2")
    runtime = runtime.replace("matrices.shape[1:] != (103, 256)", "matrices.shape[1:] != (3,)")
    runtime = runtime.replace("matrices.ndim != 4", "matrices.ndim != 3")
    runtime = runtime.replace("matrices.shape[2:] != (103, 256)", "matrices.shape[2:] != (3,)")
    runtime = runtime.replace("NativeRollout", "NativeMLPRollout")
    generated["runtime.py"] = runtime
    for name, value in generated.items():
        (target / name).write_text(value)

    # Install both predictors under the existing common optimizer/cost backend.
    path = package / "projected_jax.py"
    text = path.read_text()
    text = replace(text, "        if not is_projected_g1(model) or prediction_model not in (\n            \"kcf\",\n            \"single_integrator\",\n        ):",
        "        from kcf_mpc.models.mlp_dynamics import DirectDynamicsMLP\n"
        "        if prediction_model not in ('kcf', 'single_integrator', 'mlp') or not (\n"
        "            isinstance(model, DirectDynamicsMLP) if prediction_model == 'mlp'\n"
        "            else is_projected_g1(model)\n        ):")
    begin, end = text.index("        ls, lp = _export_mlp"), text.index("        indices = jnp.asarray")
    old = text[begin:end]
    text = text[:begin] + '''        if prediction_model == 'mlp':
            from .mlp_native.runtime import NativeMLPRollout
            self._native_rollout_kernel = NativeMLPRollout(model, array, self.device)
            self.parameters = (self._native_rollout_kernel.packed_weights,
                               self._native_rollout_kernel.batch_weights)
            self._icem_optimizer = self._icem_state = self._icem_host_state = None
            self.execution_implementation = 'native32_direct_mlp_fp32'
        else:
''' + textwrap.indent(old, "    ") + text[end:]
    begin, end = text.index("        mode_feature = model.config.command_mode_feature"), text.index("        def trajectory_cost(")
    old = text[begin:end]
    text = text[:begin] + '''        if prediction_model == 'mlp':
            def native_rollout(initial, controls, parameters):
                return self._native_rollout_kernel.forward(initial, controls, parameters[0])[0]

            def rollout(initial, controls, parameters):
                return native_rollout(initial, controls, parameters)

            def population_rollout(initial, controls, parameters):
                initials = jnp.broadcast_to(initial, (controls.shape[0], 103))
                kernel = self._native_rollout_kernel
                shape = jax.ShapeDtypeStruct(controls.shape[:2] + (103,), jnp.float32)
                return jax.ffi.ffi_call('mlp_rollout_batch_native' + kernel.registration.ffi_suffix,
                    shape, vmap_method='sequential')(initials, controls, parameters[1],
                        dt=np.float64(kernel.dt), balance=np.float64(kernel.balance))
        else:
''' + textwrap.indent(old, "    ") + text[end:]
    path.write_text(text)
    path = package / "mpc.py"
    text = path.read_text()
    text = replace(text, "            if self.prediction_model == 'mlp':\n"
        "                from kcf_mpc.mpc.mlp_jax_backend import MLPJaxMPCBackend\n"
        "                backend_type = MLPJaxMPCBackend\n", "")
    path.write_text(text)
    # The loader is retained; the separate dense-GEMM rollout is not installed.
    path = package / "mlp_jax_backend.py"
    loader = path.read_text().split("class MLPJaxMPCBackend")[0]
    path.write_text(loader)
    diffs = []
    for name in generated:
        diffs.extend(difflib.unified_diff(sources[name].splitlines(True),
                     generated[name].splitlines(True), fromfile="native/" + name,
                     tofile="mlp_native/" + name))
    (target / "template_changes.diff").write_text("".join(diffs))
    audit = dict(batch_mapping="one candidate per CUDA block, 512 threads, all horizon steps in the block",
        committed_prefix="32 cooperative blocks, 512 threads, 85792 shared bytes",
        model="direct next-state MLP, 106 inputs, three 512-unit LN/ELU layers, 103 outputs",
        common_backend="ProjectedJaxMPCBackend: unchanged cost, iCEM solve, host synchronization",
        kcf_native_sources_unchanged={name: hashlib.sha256((original/name).read_bytes()).hexdigest() for name in sources},
        generated_hashes={name: hashlib.sha256((target/name).read_bytes()).hexdigest() for name in generated})
    (target / "execution_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    return audit
