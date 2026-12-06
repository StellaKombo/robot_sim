"""Widen the isolated native MLP adapter without changing MPC or candidate batching.

The large network cannot fit its weights in the cooperative kernel's shared
cache. Read row-major weights from device memory, preserving the 32-block
committed-prefix launch and the 512-thread-per-candidate population launch.
"""
from pathlib import Path
import hashlib
import json

import mlp_native_adapter as compact


def install(snapshot, width=2688):
    compact.install(snapshot)
    package = Path(snapshot) / 'deploy_robot/kcf_mpc/mpc'
    target = package / 'mlp_native'
    dims = [106, width, width, width, 103]
    weights, biases, gamma, beta = [], [], [], []
    offset = 0
    for a, b in zip(dims, dims[1:]):
        weights.append(offset)
        offset += a * b
    for b in dims[1:]:
        biases.append(offset)
        offset += b
    for _ in range(3):
        gamma.append(offset)
        offset += width
        beta.append(offset)
        offset += width
    trainable = offset
    mean, scale, umean, uscale, eps = offset, offset + 103, offset + 206, offset + 209, offset + 212
    parameter_floats = offset + 215
    original = (package / 'native/rollout.cu').read_text()
    reduction = original[original.index('// The same two descending'):original.index('__device__ void CacheWeights')]
    normalization = original[original.index('__device__ void NormEluForward'):original.index('extern "C" __global__')]
    normalization = normalization.replace('512', str(width))
    header = f'''// Native direct MLP, 106 -> {width}^3 -> 103; FP32, no correction.
#include <cooperative_groups.h>
namespace cg = cooperative_groups;
constexpr int kBlocks = 32, kThreads = 512, kWarps = 16, kWidth = {width};
__device__ __constant__ int kWeight[4] = {{{','.join(map(str, weights))}}};
__device__ __constant__ int kBias[4] = {{{','.join(map(str, biases))}}};
__device__ __constant__ int kGamma[3] = {{{','.join(map(str, gamma))}}};
__device__ __constant__ int kBeta[3] = {{{','.join(map(str, beta))}}};
constexpr int kMean = {mean}, kScale = {scale}, kInputMean = {umean};
constexpr int kInputScale = {uscale}, kEpsilon = {eps};
'''
    grid_gemv = '''
__device__ void GridGemv(const float* input, const float* parameters,
                         int layer, float* output) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int inputs = layer == 0 ? 106 : kWidth;
  const int outputs = layer == 3 ? 103 : kWidth;
  for (int row = blockIdx.x * kWarps + warp; row < outputs; row += kBlocks * kWarps) {
    float value = 0.f;
    for (int i = lane; i < inputs; i += 32)
      value += parameters[kWeight[layer] + row * inputs + i] * input[i];
    for (int shift = 16; shift; shift >>= 1)
      value += __shfl_down_sync(0xffffffff, value, shift);
    if (!lane) output[row] = value + parameters[kBias[layer] + row];
  }
}

extern "C" __global__ void mlp_rollout_forward_kernel(
    const float* initial, const float* controls, const float* parameters,
    float* states, float* workspace, int horizon, float dt, float balance) {
  extern __shared__ float shared[];
  float* activation = shared;
  float* temporary = activation + kWidth;
  cg::grid_group grid = cg::this_grid();
  const int global_thread = blockIdx.x * kThreads + threadIdx.x;
  for (int step = 0; step < horizon; ++step) {
    const float* previous = step ? states + (step - 1) * 103 : initial;
    float* preactivation = workspace + step * 3 * kWidth;
    if (threadIdx.x < 103)
      activation[threadIdx.x] = (previous[threadIdx.x] - parameters[kMean + threadIdx.x])
                                 / parameters[kScale + threadIdx.x];
    if (threadIdx.x < 3)
      activation[103 + threadIdx.x] = (controls[step * 3 + threadIdx.x]
        - parameters[kInputMean + threadIdx.x]) / parameters[kInputScale + threadIdx.x];
    __syncthreads();
    GridGemv(activation, parameters, 0, preactivation);
    grid.sync();
    for (int layer = 0; layer < 3; ++layer) {
      NormEluForward(preactivation + layer * kWidth, parameters, layer, activation, temporary);
      GridGemv(activation, parameters, layer + 1,
        layer == 2 ? states + step * 103 : preactivation + (layer + 1) * kWidth);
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
    (target / 'rollout.cu').write_text(header + reduction + normalization + grid_gemv)
    batch = (target / 'batch.cu').read_text()
    batch = batch.replace('layer == 0 ? 106 : 512', 'layer == 0 ? 106 : kWidth')
    batch = batch.replace('layer == 3 ? 103 : 512', 'layer == 3 ? 103 : kWidth')
    batch = batch.replace('activation[512], preactivation[512]', 'activation[kWidth], preactivation[kWidth]')
    (target / 'batch.cu').write_text(batch)
    ffi = (target / 'rollout_ffi.cc').read_text()
    ffi = compact.replace(ffi, 'kParameters = 636222', f'kParameters = {parameter_floats}')
    ffi = compact.replace(ffi, 'kForwardWorkspacePerStep = 1895', f'kForwardWorkspacePerStep = {3 * width}')
    (target / 'rollout_ffi.cc').write_text(ffi)
    runtime = (target / 'runtime.py').read_text()
    runtime = compact.replace(runtime, 'PARAM_FLOATS, FORWARD_WORK_PER_STEP = 636222, 1895',
                              f'PARAM_FLOATS, FORWARD_WORK_PER_STEP = {parameter_floats}, {3 * width}')
    runtime = compact.replace(runtime, '[106, 512, 512, 512]', str(dims[:-1]))
    runtime = compact.replace(runtime, '[512, 512, 512, 103]', str(dims[1:]))
    runtime = compact.replace(runtime, 'tensors = [layer.weight.T for layer in linear]',
                              'tensors = [layer.weight for layer in linear]')
    begin = runtime.index('        batch_weights = packed.copy()')
    end = runtime.index('        self.registration = _registration()', begin)
    runtime = runtime[:begin] + '        self.batch_weights = self.packed_weights\n' + runtime[end:]
    (target / 'runtime.py').write_text(runtime)
    audit = dict(model=f'106 -> {width} -> {width} -> {width} -> 103',
        trainable_parameters=trainable, parameter_buffer_floats=parameter_floats,
        batch_mapping='Unchanged: one candidate per CUDA block, 512 threads, sequential horizon.',
        prefix_mapping='Unchanged: 32 cooperative blocks, 512 threads, 85792 reserved shared bytes.',
        capacity_adaptation='Prefix weights streamed from global memory: the larger weights do not fit the historical shared cache. Population GEMV/LN/ELU primitives retained with larger dimensions.',
        optimizer_cost_scheduler='Historical common implementations unchanged.',
        generated_hashes={name: hashlib.sha256((target/name).read_bytes()).hexdigest()
                          for name in ('rollout.cu','batch.cu','rollout_ffi.cc','runtime.py')})
    # Explicit source audit, without following any build-cache directories.
    audit['kcf_native_sources_unchanged'] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (package/'native').iterdir() if p.is_file() and p.suffix in ('.py','.cu','.cc','.cuh')}
    (target / 'execution_audit.json').write_text(json.dumps(audit, indent=2)+'\n')
    return audit
