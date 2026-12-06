"""Direct-MLP adapter for the frozen walking timing experiment.

Uses the recorded iCEM optimizer and host synchronization unchanged. Candidate
states are propagated sequentially, with dense network operations batched over
the population. No physics correction or residual prediction is introduced.
This module is installed only in the experiment's isolated source snapshot.
"""
from pathlib import Path
import json
import os
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import torch

from kcf_mpc.models.mlp_dynamics import DirectDynamicsMLP, DirectMLPConfig
from kcf_mpc.mpc.jax_networks import _apply_mlp, _export_mlp
from kcf_mpc.mpc.projected_jax import ProjectedJaxMPCBackend
from kcf_mpc.mpc.tracking import tracking_features_jax


def load_mlp(results_dir, device, checkpoint_choice):
    directory = Path(results_dir)
    config = json.loads((directory / "config.json").read_text())
    if config["model_type"] != "direct_mlp_v1" or config.get("projection"):
        raise ValueError("Expected the supplied unprojected direct MLP")
    if config.get("residual_prediction") or checkpoint_choice != "final":
        raise ValueError("Use the selected final direct-prediction checkpoint")
    with np.load(directory / "normalization.npz", allow_pickle=False) as data:
        normalization = {key: data[key].copy() for key in data.files}
    model = DirectDynamicsMLP(DirectMLPConfig.from_mapping(config), normalization,
                              dt=config["sample_dt"])
    globals_ = torch.serialization.get_unsafe_globals_in_checkpoint(directory / "model_final.pt")
    allowed = {"numpy._core.multiarray._reconstruct", "numpy.ndarray", "numpy.dtype"}
    if not set(globals_) <= allowed:
        raise ValueError(f"Unexpected checkpoint metadata types: {globals_}")
    safe = [np._core.multiarray._reconstruct, np.ndarray, np.dtype]
    safe += [type(np.dtype(key)) for key in
             ("float64", "float32", "int64", "int32", "uint64", "uint32", "bool")]
    with torch.serialization.safe_globals(safe):
        checkpoint = torch.load(directory / "model_final.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.normalizer.assert_matches(normalization)
    # The shared controller expects these feedback-interface descriptors. They
    # do not change the network, its inputs, or its prediction semantics.
    model.config = SimpleNamespace(**vars(model.config), L_embed=0,
                                   lifting_input_dim=model.config.state_dim)
    model.to(device).eval().requires_grad_(False)
    return model, config, {"choice": "final", "filename": "model_final.pt",
                           "epoch": checkpoint["completed_epoch"],
                           "rollout_horizon": checkpoint["rollout_horizon"]}


class MLPJaxMPCBackend(ProjectedJaxMPCBackend):
    """Reuse the original solve/validation/sampler state and replace prediction."""

    def __init__(self, model, horizon, tracking_feature_indices, state_weights,
                 input_weight, *, platform="cpu", preallocate=False,
                 compiler_options=None, scan_unroll=1, pinned_host_output=False,
                 compilation_cache_dir=None, command_change_weights=None,
                 terminal_state_weights=None, prediction_sample_period=.02,
                 prediction_model="mlp"):
        if not isinstance(model, DirectDynamicsMLP) or prediction_model != "mlp":
            raise ValueError("MLP backend requires the direct MLP checkpoint")
        if model.config.state_dim != 103 or model.config.input_dim != 3:
            raise ValueError("The walking experiment uses the 103-state schema")
        if not np.isclose(model.dt, prediction_sample_period, rtol=0, atol=1e-12):
            raise ValueError("Prediction timestep differs from training")
        self.horizon, self.input_dim, self.observation_dim = int(horizon), 3, 103
        self.tracking_feature_indices = tuple(int(i) for i in tracking_feature_indices)
        self.tracked_dim = len(self.tracking_feature_indices)
        self.model_dt = model.dt
        self.dtype = np.dtype("float64" if model.normalizer.state_mean.dtype == torch.float64
                              else "float32")
        jax.config.update("jax_enable_x64", True)
        os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", str(bool(preallocate)).lower())
        self.device = jax.devices(platform)[0]
        self.pinned_host_output = bool(pinned_host_output)
        if self.pinned_host_output and self.device.platform != "gpu":
            raise ValueError("Pinned host output requires the GPU")
        self.compilation_cache_dir = None
        if compilation_cache_dir is not None:
            cache = Path(os.environ.get("JAX_COMPILATION_CACHE_DIR", compilation_cache_dir)).resolve()
            cache.mkdir(mode=0o700, parents=True, exist_ok=True)
            if cache.stat().st_mode & 0o022:
                raise ValueError("Compilation cache must not be group/world writable")
            self.compilation_cache_dir = str(cache)
            jax.config.update("jax_compilation_cache_dir", str(cache))
        self.compiler_options = dict(compiler_options or {})
        self.scan_unroll = min(int(scan_unroll), self.horizon)
        if self.horizon < 1 or self.scan_unroll < 1:
            raise ValueError("Positive horizon and scan unrolling are required")

        def array(value):
            if isinstance(value, torch.Tensor):
                value = value.detach().cpu().numpy()
            return jax.device_put(np.array(value, dtype=self.dtype, copy=True), self.device)

        self._array = array
        specifications, network = _export_mlp(model.network, array)
        normalizer = tuple(array(getattr(model.normalizer, key)) for key in
                           ("state_mean", "state_scale", "input_mean", "input_scale"))
        self.parameters = network, normalizer
        self._icem_optimizer = self._icem_state = self._icem_host_state = None
        self._native_rollout_kernel = None
        self.execution_implementation = "jax_batched_direct_mlp_fp32"
        indices = jnp.asarray(self.tracking_feature_indices, dtype=jnp.int32)
        weights = array(state_weights)
        terminal = array(np.zeros(self.tracked_dim) if terminal_state_weights is None
                         else terminal_state_weights)
        change = np.asarray(0.0 if command_change_weights is None else command_change_weights)
        if change.ndim == 0:
            change = np.full(3, float(change))
        self.has_command_change_cost = bool(np.any(change))
        change = array(change)

        def next_state(state, control, parameters):
            network, (mean, scale, umean, uscale) = parameters
            features = jnp.concatenate(((state - mean) / scale,
                                        (control - umean) / uscale), axis=-1)
            return _apply_mlp(features, network, specifications) * scale + mean

        def rollout(initial, controls, parameters):
            # A committed prefix is one trajectory; retain a batch dimension so
            # the same dense-network arithmetic is used during population solves.
            def step(previous, command):
                following = next_state(previous, command[None], parameters)
                return following, following[0]
            return jax.lax.scan(step, initial[None], controls,
                                unroll=min(self.scan_unroll, controls.shape[0]))[1]

        def population_rollout(initial, controls, parameters):
            def step(previous, command):
                following = next_state(previous, command, parameters)
                return following, following
            initial = jnp.broadcast_to(initial, (controls.shape[0], 103))
            states = jax.lax.scan(step, initial, jnp.swapaxes(controls, 0, 1),
                                  unroll=min(self.scan_unroll, controls.shape[1]))[1]
            return jnp.swapaxes(states, 0, 1)

        def population_cost(initial, controls, reference, preceding, parameters):
            states = population_rollout(initial, controls, parameters)
            error = tracking_features_jax(states)[..., indices] - reference
            differences = jnp.concatenate((controls[..., :1, :] - preceding,
                                            controls[..., 1:, :] - controls[..., :-1, :]), axis=-2)
            return (jnp.sum(weights * error ** 2, axis=(-2, -1))
                    + float(input_weight) * jnp.sum(controls ** 2, axis=(-2, -1))
                    + jnp.sum(terminal * error[..., -1, :] ** 2, axis=-1)
                    + jnp.sum(change * differences ** 2, axis=(-2, -1)))

        options = {"compiler_options": self.compiler_options or None}
        self._population_cost_function = population_cost
        self._population_cost = jax.jit(population_cost, **options)
        self._population_rollout = jax.jit(population_rollout, **options)
        self._native_rollout = jax.jit(rollout, **options)
        if self.pinned_host_output:
            options["out_shardings"] = jax.sharding.SingleDeviceSharding(
                self.device, memory_kind="pinned_host")
        self._rollout = jax.jit(rollout, **options)
