# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, UFACTORY Inc.
"""Thin Stable-Baselines3 VecEnv, strict JSON VecNormalize (no pickle), and PPO/SAC adapters."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
from gymnasium import spaces
from stable_baselines3 import A2C, DDPG, PPO, SAC, TD3
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.running_mean_std import RunningMeanStd
from stable_baselines3.common.vec_env import VecEnv, VecNormalize
from stable_baselines3.common.vec_env.base_vec_env import VecEnvIndices, VecEnvObs, VecEnvStepReturn

from .artifacts import (
    ArtifactError,
    CheckpointManifest,
    load_checkpoint_manifest,
    write_checkpoint_manifest,
)
from .env_protocol import (
    SB3_ALGORITHMS,
    SB3_TRAINABLE_ALGORITHMS,
    TERMINAL_OBS_ENV_IDS_KEY,
    TERMINAL_OBSERVATIONS_KEY,
    BatchedEnvProtocol,
    env_action_bounds,
    resolve_action_bounds,
    validate_batched_env,
)

_SB3_ALGORITHM_MAP: dict[str, type[BaseAlgorithm]] = {
    "PPO": PPO,
    "SAC": SAC,
    "TD3": TD3,
    "A2C": A2C,
    "DDPG": DDPG,
}
_ACTIVATION_MAP: dict[str, type[torch.nn.Module]] = {
    "elu": torch.nn.ELU,
    "relu": torch.nn.ReLU,
    "tanh": torch.nn.Tanh,
    "silu": torch.nn.SiLU,
    "gelu": torch.nn.GELU,
}


def resolve_sb3_algorithm(name: str) -> type[BaseAlgorithm]:
    key = str(name).strip().upper()
    if key not in SB3_ALGORITHMS or key not in _SB3_ALGORITHM_MAP:
        raise ValueError(f"unsupported SB3 algorithm {name!r}; expected one of {SB3_ALGORITHMS}")
    return _SB3_ALGORITHM_MAP[key]


def _sb3_model_algorithm_name(model: BaseAlgorithm) -> str:
    for cls in type(model).__mro__:
        for name, target in _SB3_ALGORITHM_MAP.items():
            if cls is target:
                return name
    raise ValueError(
        f"unsupported SB3 model type {type(model).__name__}; expected one of {SB3_ALGORITHMS}"
    )


def _extract_obs(obs: Any, obs_key: str | None) -> Any:
    if isinstance(obs, Mapping):
        if obs_key is not None:
            if obs_key not in obs:
                raise KeyError(f"observation key {obs_key!r} not found in {sorted(obs)}")
            return obs[obs_key]
        return {str(k): v for k, v in obs.items()}
    if obs_key is not None:
        raise ValueError(
            f"obs_key={obs_key!r} requires mapping observations, got {type(obs).__name__}"
        )
    return obs


def _to_numpy_obs(obs: Any) -> np.ndarray | dict[str, np.ndarray]:
    if isinstance(obs, Mapping):
        return {
            str(k): v.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()
            for k, v in obs.items()
        }
    if isinstance(obs, torch.Tensor):
        return obs.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()
    raise TypeError(
        f"unsupported observation type {type(obs).__name__}; expected torch.Tensor or Mapping"
    )


def _slice_numpy_obs(obs: VecEnvObs, index: int) -> np.ndarray | dict[str, np.ndarray]:
    if isinstance(obs, dict):
        return {k: v[index].copy() for k, v in obs.items()}
    return np.asarray(obs[index], dtype=np.float32).copy()


class Sb3VecEnvWrapper(VecEnv):
    """Stable-Baselines3 ``VecEnv`` adapter over ``BatchedEnvProtocol``."""

    def __init__(
        self,
        env: BatchedEnvProtocol,
        *,
        obs_key: str | None = None,
        action_bounds: tuple[Any, Any] | None = None,
        record_episode_stats: bool = True,
        randomize_initial_episode_length: bool = False,
    ) -> None:
        validate_batched_env(env)
        self._env = env
        self._obs_key = obs_key
        self._record_episode_stats = bool(record_episode_stats)
        self._randomize_initial_ep_len_pending = bool(randomize_initial_episode_length)
        self._pending_actions: np.ndarray | None = None
        self.last_extras: dict[str, Any] = {}
        self._t_start = time.monotonic()

        sample_obs = _extract_obs(env.get_observations(), obs_key)
        if isinstance(sample_obs, Mapping):
            obs_space: spaces.Space[Any] = spaces.Dict(
                {
                    k: spaces.Box(
                        -np.inf, np.inf, shape=tuple(int(d) for d in v.shape[1:]), dtype=np.float32
                    )
                    for k, v in sample_obs.items()
                }
            )
        elif isinstance(sample_obs, torch.Tensor):
            obs_space = spaces.Box(
                -np.inf, np.inf, shape=tuple(int(d) for d in sample_obs.shape[1:]), dtype=np.float32
            )
        else:
            raise TypeError(f"unsupported observation type {type(sample_obs).__name__}")

        if action_bounds is not None:
            low, high = resolve_action_bounds(
                action_bounds,
                num_actions=int(env.num_actions),
                action_clip=getattr(env, "action_clip", None),
            )
        else:
            low, high = env_action_bounds(env)
        act_space = spaces.Box(
            low=np.asarray(low, dtype=np.float32),
            high=np.asarray(high, dtype=np.float32),
            dtype=np.float32,
        )

        self._ep_returns = torch.zeros(int(env.num_envs), device=env.device, dtype=torch.float32)
        self._ep_lengths = torch.zeros(int(env.num_envs), device=env.device, dtype=torch.int64)
        super().__init__(int(env.num_envs), obs_space, act_space)

    @property
    def base_env(self) -> BatchedEnvProtocol:
        return self._env

    @property
    def device(self) -> Any:
        return self._env.device

    def reset(self) -> VecEnvObs:
        obs, extras = self._env.reset()
        self._ep_returns.zero_()
        self._ep_lengths.zero_()
        self.last_extras = dict(extras)
        if self._randomize_initial_ep_len_pending:
            self._randomize_initial_ep_len_pending = False
            random_steps = torch.randint_like(
                self._env.episode_length_buf, high=int(self._env.max_episode_length)
            )
            self._env.episode_length_buf.copy_(random_steps)
            obs = self._env.get_observations()
        self.reset_infos = [{} for _ in range(self.num_envs)]
        return _to_numpy_obs(_extract_obs(obs, self._obs_key))

    def step_async(self, actions: np.ndarray) -> None:
        self._pending_actions = np.asarray(actions, dtype=np.float32)

    def step_wait(self) -> VecEnvStepReturn:
        if self._pending_actions is None:
            raise RuntimeError("step_wait() called before step_async()")
        pending = self._pending_actions
        self._pending_actions = None
        actions_t = torch.as_tensor(
            np.ascontiguousarray(pending, dtype=np.float32), device=self._env.device
        )
        if actions_t.shape != (self.num_envs, int(self._env.num_actions)):
            raise ValueError(
                f"Action shape {tuple(actions_t.shape)} does not match ({self.num_envs}, {self._env.num_actions})"
            )
        if not torch.isfinite(actions_t).all():
            raise RuntimeError("policy emitted a non-finite action")

        result = self._env.step(actions_t)
        if not isinstance(result, tuple) or len(result) != 5:
            raise TypeError(
                "BatchedEnvProtocol.step must return a 5-tuple (obs, rewards, terminated, truncated, extras)"
            )
        obs_t, rewards_t, terminated_t, truncated_t, extras = result
        self.last_extras = extras

        rewards_f = rewards_t.detach().to(dtype=torch.float32)
        self._ep_returns += rewards_f
        self._ep_lengths += 1
        dones_t = terminated_t.bool() | truncated_t.bool()

        obs_np = _to_numpy_obs(_extract_obs(obs_t, self._obs_key))
        rewards_np = rewards_f.cpu().numpy()
        dones_np = dones_t.detach().cpu().numpy()
        infos: list[dict[str, Any]] = [{} for _ in range(self.num_envs)]

        if bool(dones_t.any()):
            done_idx = dones_t.nonzero(as_tuple=False).flatten()
            done_ids = done_idx.detach().cpu().tolist()
            trunc_done = truncated_t[done_idx].bool().detach().cpu().tolist()
            ep_ret_done = self._ep_returns[done_idx].detach().cpu().tolist()
            ep_len_done = self._ep_lengths[done_idx].detach().cpu().tolist()
            self._ep_returns[done_idx] = 0.0
            self._ep_lengths[done_idx] = 0

            term_np: VecEnvObs | None = None
            id_to_row: dict[int, int] = {}
            raw_term = extras.get(TERMINAL_OBSERVATIONS_KEY)
            if raw_term is not None:
                term_np = _to_numpy_obs(_extract_obs(raw_term, self._obs_key))
                term_len = (
                    len(next(iter(term_np.values()))) if isinstance(term_np, dict) else len(term_np)
                )
                raw_ids = extras.get(TERMINAL_OBS_ENV_IDS_KEY)
                if raw_ids is not None:
                    id_to_row = {
                        int(eid): pos for pos, eid in enumerate(raw_ids.detach().cpu().tolist())
                    }
                elif term_len == self.num_envs:
                    id_to_row = {int(eid): int(eid) for eid in done_ids}
                elif term_len == len(done_ids):
                    id_to_row = {int(eid): pos for pos, eid in enumerate(done_ids)}

            now_s = round(time.monotonic() - self._t_start, 6)
            for pos, env_id in enumerate(done_ids):
                info = infos[env_id]
                info["TimeLimit.truncated"] = bool(trunc_done[pos])
                if term_np is not None and env_id in id_to_row:
                    info["terminal_observation"] = _slice_numpy_obs(term_np, id_to_row[env_id])
                if self._record_episode_stats:
                    info["episode"] = {
                        "r": float(ep_ret_done[pos]),
                        "l": int(ep_len_done[pos]),
                        "t": now_s,
                    }

        return obs_np, rewards_np, dones_np, infos

    def close(self) -> None:
        close_fn = getattr(self._env, "close", None)
        if callable(close_fn):
            close_fn()

    def get_attr(self, attr_name: str, indices: VecEnvIndices = None) -> list[Any]:
        target_indices = list(self._get_indices(indices))
        value = (
            getattr(self._env, attr_name, None)
            if attr_name == "render_mode"
            else getattr(self._env, attr_name)
        )
        return [value for _ in target_indices]

    def set_attr(self, attr_name: str, value: Any, indices: VecEnvIndices = None) -> None:
        _ = self._get_indices(indices)
        setattr(self._env, attr_name, value)

    def env_method(
        self,
        method_name: str,
        *method_args: Any,
        indices: VecEnvIndices = None,
        **method_kwargs: Any,
    ) -> list[Any]:
        target_indices = list(self._get_indices(indices))
        result = getattr(self._env, method_name)(*method_args, **method_kwargs)
        return [result for _ in target_indices]

    def env_is_wrapped(self, wrapper_class: type[Any], indices: VecEnvIndices = None) -> list[bool]:
        _ = wrapper_class
        return [False for _ in self._get_indices(indices)]


def _rms_to_dict(rms: RunningMeanStd) -> dict[str, Any]:
    mean = np.asarray(rms.mean, dtype=np.float64)
    var = np.asarray(rms.var, dtype=np.float64)
    count = float(rms.count)
    if not (
        np.isfinite(mean).all() and np.isfinite(var).all() and math.isfinite(count) and count > 0.0
    ):
        raise ArtifactError(
            "VecNormalize RunningMeanStd contains non-finite values or non-positive count"
        )
    return {"mean": mean.tolist(), "var": var.tolist(), "count": count}


def _assert_numeric_no_booleans(value: Any, *, label: str) -> None:
    """Recursively reject booleans and non-numeric values before NumPy coercion."""
    if isinstance(value, (bool, np.bool_)):
        raise ArtifactError(f"VecNormalize {label} must not contain booleans")
    if isinstance(value, (int, float, np.integer, np.floating)):
        return
    if isinstance(value, np.ndarray):
        if value.dtype == np.bool_:
            raise ArtifactError(f"VecNormalize {label} must not contain booleans")
        if value.dtype == object:
            for item in value.flat:
                _assert_numeric_no_booleans(item, label=label)
        elif not (
            np.issubdtype(value.dtype, np.integer) or np.issubdtype(value.dtype, np.floating)
        ):
            raise ArtifactError(f"VecNormalize {label} must be numeric, got dtype {value.dtype}")
        return
    if isinstance(value, (list, tuple)):
        for item in value:
            _assert_numeric_no_booleans(item, label=label)
        return
    raise ArtifactError(
        f"VecNormalize {label} must be a numeric scalar or array, got {type(value).__name__}"
    )


def _dict_to_rms(raw: Any, *, label: str, expect_scalar: bool = False) -> RunningMeanStd:
    if not isinstance(raw, Mapping) or set(raw) != {"mean", "var", "count"}:
        raise ArtifactError(f"VecNormalize {label} must contain exactly mean, var, and count")
    if isinstance(raw["count"], (bool, np.bool_)) or not isinstance(
        raw["count"], (int, float, np.integer, np.floating)
    ):
        raise ArtifactError(f"VecNormalize {label} count must be a finite positive number")
    for field_name in ("mean", "var"):
        _assert_numeric_no_booleans(raw[field_name], label=f"{label}.{field_name}")
    try:
        mean = np.asarray(raw["mean"], dtype=np.float64)
        var = np.asarray(raw["var"], dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ArtifactError(f"VecNormalize {label} mean/var must be numeric: {exc}") from exc
    count = float(raw["count"])
    if mean.shape != var.shape:
        raise ArtifactError(f"VecNormalize {label} mean and var shapes do not match")
    if expect_scalar and mean.shape != ():
        raise ArtifactError(f"VecNormalize {label} must be scalar (shape ()), got {mean.shape}")
    if (
        not np.isfinite(mean).all()
        or not np.isfinite(var).all()
        or np.any(var < 0.0)
        or not math.isfinite(count)
        or count <= 0.0
    ):
        raise ArtifactError(f"VecNormalize {label} has non-finite or invalid statistics")
    rms = RunningMeanStd(shape=mean.shape)
    rms.mean = mean
    rms.var = var
    rms.count = count
    return rms


def _is_flat_rms_mapping(raw: Any) -> bool:
    return isinstance(raw, Mapping) and set(raw) == {"mean", "var", "count"}


def save_vec_normalize_stats(vec_normalize: VecNormalize, path: str | Path) -> Path:
    """Serialize ``VecNormalize`` running statistics to strict finite JSON (no pickle)."""
    norm_obs = bool(vec_normalize.norm_obs)
    norm_reward = bool(vec_normalize.norm_reward)
    obs_rms_raw = getattr(vec_normalize, "obs_rms", None)
    obs_rms_payload: Any
    if obs_rms_raw is None:
        if norm_obs:
            raise ArtifactError("VecNormalize has norm_obs=True but obs_rms is missing")
        obs_rms_payload = None
    elif isinstance(obs_rms_raw, Mapping):
        obs_rms_payload = {str(k): _rms_to_dict(rms) for k, rms in obs_rms_raw.items()}
    else:
        obs_rms_payload = _rms_to_dict(obs_rms_raw)

    ret_rms_raw = getattr(vec_normalize, "ret_rms", None)
    if ret_rms_raw is None:
        if norm_reward:
            raise ArtifactError("VecNormalize has norm_reward=True but ret_rms is missing")
        ret_rms_payload = None
    else:
        ret_rms_payload = _rms_to_dict(ret_rms_raw)
        if np.asarray(ret_rms_payload["mean"], dtype=np.float64).shape != ():
            raise ArtifactError("VecNormalize ret_rms must be scalar")

    norm_obs_keys = getattr(vec_normalize, "norm_obs_keys", None)
    payload = {
        "norm_obs": norm_obs,
        "norm_reward": norm_reward,
        "clip_obs": float(vec_normalize.clip_obs),
        "clip_reward": float(vec_normalize.clip_reward),
        "gamma": float(vec_normalize.gamma),
        "epsilon": float(vec_normalize.epsilon),
        "norm_obs_keys": None if norm_obs_keys is None else [str(k) for k in norm_obs_keys],
        "obs_rms": obs_rms_payload,
        "ret_rms": ret_rms_payload,
    }
    for key in ("clip_obs", "clip_reward", "gamma", "epsilon"):
        if not math.isfinite(float(payload[key])):
            raise ArtifactError(f"VecNormalize {key} must be finite")
    target = Path(path)
    target.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )
    return target


def load_vec_normalize_stats(path: str | Path) -> dict[str, Any]:
    """Load and validate strict JSON ``VecNormalize`` statistics (no pickle)."""
    source = Path(path)
    try:
        data = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ArtifactError(f"cannot read VecNormalize statistics {source}: {exc}") from exc
    required = {
        "norm_obs",
        "norm_reward",
        "clip_obs",
        "clip_reward",
        "gamma",
        "epsilon",
        "norm_obs_keys",
        "obs_rms",
        "ret_rms",
    }
    if (
        not isinstance(data, dict)
        or not required.issubset(data)
        or bool(set(data) - required - {"schema_version"})
    ):
        raise ArtifactError(f"invalid VecNormalize statistics in {source}")
    for key in ("norm_obs", "norm_reward"):
        if not isinstance(data[key], bool):
            raise ArtifactError(f"VecNormalize {key} must be a boolean, got {data[key]!r}")
    norm_keys = data["norm_obs_keys"]
    if norm_keys is not None and (
        not isinstance(norm_keys, list) or not all(isinstance(k, str) for k in norm_keys)
    ):
        raise ArtifactError(
            f"VecNormalize norm_obs_keys must be null or a list of strings, got {norm_keys!r}"
        )
    for key in ("clip_obs", "clip_reward", "gamma", "epsilon"):
        val = data[key]
        if (
            isinstance(val, bool)
            or not isinstance(val, (int, float))
            or not math.isfinite(float(val))
        ):
            raise ArtifactError(f"VecNormalize {key} must be finite")
    if float(data["epsilon"]) <= 0.0:
        raise ArtifactError("VecNormalize epsilon must be positive")

    obs_rms_data = data["obs_rms"]
    if obs_rms_data is None:
        if data["norm_obs"]:
            raise ArtifactError("VecNormalize norm_obs=True requires non-null obs_rms")
    elif _is_flat_rms_mapping(obs_rms_data):
        _dict_to_rms(obs_rms_data, label="obs_rms")
    elif isinstance(obs_rms_data, Mapping):
        for key, item in obs_rms_data.items():
            _dict_to_rms(item, label=f"obs_rms[{key}]")
    else:
        raise ArtifactError("invalid obs_rms structure in VecNormalize statistics")

    if data["ret_rms"] is None:
        if data["norm_reward"]:
            raise ArtifactError("VecNormalize norm_reward=True requires non-null scalar ret_rms")
    else:
        _dict_to_rms(data["ret_rms"], label="ret_rms", expect_scalar=True)
    return data


def validate_vec_normalize_stats_for_space(
    stats: Mapping[str, Any], observation_space: Any
) -> None:
    """Validate JSON ``VecNormalize`` ``obs_rms`` keys and shapes strictly against ``observation_space``."""
    from gymnasium import spaces

    if not isinstance(stats.get("norm_obs"), bool):
        raise ArtifactError(
            f"VecNormalize norm_obs must be a boolean, got {stats.get('norm_obs')!r}"
        )
    if not isinstance(stats.get("norm_reward"), bool):
        raise ArtifactError(
            f"VecNormalize norm_reward must be a boolean, got {stats.get('norm_reward')!r}"
        )
    if stats.get("ret_rms") is not None:
        _dict_to_rms(stats["ret_rms"], label="ret_rms", expect_scalar=True)
    elif stats["norm_reward"]:
        raise ArtifactError("VecNormalize norm_reward=True requires scalar ret_rms")

    obs_rms = stats["obs_rms"]
    norm_keys = stats.get("norm_obs_keys")
    if norm_keys is not None and (
        not isinstance(norm_keys, list) or not all(isinstance(k, str) for k in norm_keys)
    ):
        raise ArtifactError(
            f"VecNormalize norm_obs_keys must be null or list[str], got {norm_keys!r}"
        )
    if not stats["norm_obs"] and obs_rms is None:
        if isinstance(observation_space, spaces.Dict) and norm_keys is not None:
            unknown = [k for k in norm_keys if k not in observation_space.spaces]
            if unknown:
                raise ArtifactError(f"VecNormalize norm_obs_keys contains unknown keys {unknown!r}")
        return
    if obs_rms is None:
        raise ArtifactError("VecNormalize norm_obs=True requires obs_rms statistics")

    if isinstance(observation_space, spaces.Dict):
        if not isinstance(obs_rms, Mapping) or _is_flat_rms_mapping(obs_rms):
            raise ArtifactError("VecNormalize expected dict obs_rms for Dict observation space")
        if norm_keys is not None:
            unknown = [k for k in norm_keys if k not in observation_space.spaces]
            if unknown:
                raise ArtifactError(f"VecNormalize norm_obs_keys contains unknown keys {unknown!r}")
            expected_keys = set(norm_keys)
        else:
            expected_keys = set(observation_space.spaces.keys())
        actual_keys = set(obs_rms.keys())
        missing = sorted(expected_keys - actual_keys)
        extra = sorted(actual_keys - expected_keys)
        if missing:
            raise ArtifactError(f"VecNormalize obs_rms missing key(s) {missing!r}")
        if extra:
            raise ArtifactError(f"VecNormalize obs_rms has unexpected key(s) {extra!r}")
        for key in sorted(expected_keys):
            subspace = observation_space.spaces[key]
            rms = _dict_to_rms(obs_rms[key], label=f"obs_rms[{key}]")
            if rms.mean.shape != tuple(subspace.shape):
                raise ArtifactError(
                    f"VecNormalize obs_rms[{key}] shape {rms.mean.shape} != space shape {tuple(subspace.shape)}"
                )
        return

    if norm_keys is not None:
        raise ArtifactError("VecNormalize norm_obs_keys is only valid for Dict observation spaces")
    if not _is_flat_rms_mapping(obs_rms):
        raise ArtifactError("VecNormalize expected flat obs_rms for Box observation space")
    rms = _dict_to_rms(obs_rms, label="obs_rms")
    expected_shape = tuple(observation_space.shape)
    if rms.mean.shape != expected_shape:
        raise ArtifactError(
            f"VecNormalize obs_rms shape {rms.mean.shape} != observation_space shape {expected_shape}"
        )


def apply_vec_normalize_stats(
    vec_normalize: VecNormalize, stats: Mapping[str, Any]
) -> VecNormalize:
    """Restore validated JSON statistics onto an existing ``VecNormalize`` wrapper."""
    vec_normalize.norm_obs = bool(stats["norm_obs"])
    vec_normalize.norm_reward = bool(stats["norm_reward"])
    vec_normalize.clip_obs = float(stats["clip_obs"])
    vec_normalize.clip_reward = float(stats["clip_reward"])
    vec_normalize.gamma = float(stats["gamma"])
    vec_normalize.epsilon = float(stats["epsilon"])
    vec_normalize.norm_obs_keys = (
        None if stats["norm_obs_keys"] is None else list(stats["norm_obs_keys"])
    )

    obs_rms_raw = stats["obs_rms"]
    existing_obs_rms = getattr(vec_normalize, "obs_rms", None)
    if obs_rms_raw is None:
        if vec_normalize.norm_obs:
            raise ArtifactError("VecNormalize norm_obs=True requires non-null obs_rms")
    elif isinstance(existing_obs_rms, dict):
        if not isinstance(obs_rms_raw, Mapping) or _is_flat_rms_mapping(obs_rms_raw):
            raise ArtifactError("VecNormalize expected dict obs_rms statistics")
        target_keys = (
            list(vec_normalize.norm_obs_keys)
            if vec_normalize.norm_obs_keys is not None
            else list(existing_obs_rms.keys())
        )
        restored_map: dict[str, RunningMeanStd] = {}
        for key in target_keys:
            if key not in obs_rms_raw:
                raise ArtifactError(f"VecNormalize statistics missing key {key!r}")
            restored = _dict_to_rms(obs_rms_raw[key], label=f"obs_rms[{key}]")
            if key in existing_obs_rms and restored.mean.shape != existing_obs_rms[key].mean.shape:
                raise ArtifactError(f"VecNormalize shape mismatch for key {key!r}")
            restored_map[key] = restored
        vec_normalize.obs_rms = restored_map
    elif existing_obs_rms is not None:
        restored = _dict_to_rms(obs_rms_raw, label="obs_rms")
        if restored.mean.shape != existing_obs_rms.mean.shape:
            raise ArtifactError(
                f"VecNormalize obs_rms shape mismatch: expected {existing_obs_rms.mean.shape}, "
                f"got {restored.mean.shape}"
            )
        vec_normalize.obs_rms = restored
    else:
        if _is_flat_rms_mapping(obs_rms_raw):
            vec_normalize.obs_rms = _dict_to_rms(obs_rms_raw, label="obs_rms")
        elif isinstance(obs_rms_raw, Mapping):
            vec_normalize.obs_rms = {
                k: _dict_to_rms(v, label=f"obs_rms[{k}]") for k, v in obs_rms_raw.items()
            }
        else:
            raise ArtifactError("invalid obs_rms structure in VecNormalize statistics")

    if stats["ret_rms"] is not None:
        vec_normalize.ret_rms = _dict_to_rms(stats["ret_rms"], label="ret_rms", expect_scalar=True)
    elif vec_normalize.norm_reward:
        raise ArtifactError("VecNormalize norm_reward=True requires scalar ret_rms")
    return vec_normalize


def _normalize_array_with_rms(
    arr: np.ndarray,
    *,
    mean: np.ndarray,
    var: np.ndarray,
    epsilon: float,
    clip_obs: float,
) -> np.ndarray:
    obs_arr = np.asarray(arr, dtype=np.float64)
    if obs_arr.shape != mean.shape and not (
        obs_arr.ndim == mean.ndim + 1 and obs_arr.shape[1:] == mean.shape
    ):
        raise ArtifactError(
            f"VecNormalize obs shape {obs_arr.shape} does not match statistics shape {mean.shape} "
            "(implicit broadcasting is forbidden)"
        )
    normalized = (obs_arr - mean) / np.sqrt(var + epsilon)
    return np.asarray(np.clip(normalized, -clip_obs, clip_obs), dtype=np.float32)


def normalize_obs_with_stats(
    obs: np.ndarray | Mapping[str, np.ndarray],
    stats: Mapping[str, Any] | VecNormalize,
) -> np.ndarray | dict[str, np.ndarray]:
    """Read-only observation normalization using JSON stats or a ``VecNormalize`` instance."""
    if isinstance(stats, VecNormalize):
        norm_obs = bool(stats.norm_obs)
        clip_obs = float(stats.clip_obs)
        epsilon = float(stats.epsilon)
        norm_keys = getattr(stats, "norm_obs_keys", None)
        obs_rms = getattr(stats, "obs_rms", None)
    else:
        if not isinstance(stats["norm_obs"], bool):
            raise ArtifactError(
                f"VecNormalize norm_obs must be a boolean, got {stats['norm_obs']!r}"
            )
        norm_obs = stats["norm_obs"]
        clip_obs = float(stats["clip_obs"])
        epsilon = float(stats["epsilon"])
        norm_keys = stats.get("norm_obs_keys")
        obs_rms = stats.get("obs_rms")

    if not norm_obs:
        if isinstance(obs, Mapping):
            return {str(k): np.asarray(v, dtype=np.float32) for k, v in obs.items()}
        return np.asarray(obs, dtype=np.float32)

    if obs_rms is None:
        raise ArtifactError("VecNormalize norm_obs=True requires non-null obs_rms")

    def _rms_arrays(entry: Any) -> tuple[np.ndarray, np.ndarray]:
        if isinstance(entry, RunningMeanStd):
            return np.asarray(entry.mean, dtype=np.float64), np.asarray(entry.var, dtype=np.float64)
        return np.asarray(entry["mean"], dtype=np.float64), np.asarray(
            entry["var"], dtype=np.float64
        )

    if isinstance(obs, Mapping):
        if not isinstance(obs_rms, Mapping):
            raise ArtifactError("VecNormalize expected dict obs_rms for Dict observation")
        out: dict[str, np.ndarray] = {}
        for key, value in obs.items():
            key_s = str(key)
            if norm_keys is None or key_s in norm_keys:
                if key_s not in obs_rms:
                    raise ArtifactError(f"VecNormalize obs_rms missing key {key_s!r}")
                mean, var = _rms_arrays(obs_rms[key_s])
                out[key_s] = _normalize_array_with_rms(
                    value, mean=mean, var=var, epsilon=epsilon, clip_obs=clip_obs
                )
            else:
                out[key_s] = np.asarray(value, dtype=np.float32)
        return out

    mean, var = _rms_arrays(obs_rms)
    return _normalize_array_with_rms(obs, mean=mean, var=var, epsilon=epsilon, clip_obs=clip_obs)


def save_sb3_checkpoint(
    model: BaseAlgorithm,
    checkpoint_path: str | Path,
    *,
    task: str,
    robot: str,
    config: Mapping[str, Any],
    executor_action_contract: str,
    vec_normalize: VecNormalize | None = None,
    algorithm: str | None = None,
    servo_lag: Mapping[str, Any] | None = None,
    collision_sensitivity: int = 0,
    env_contract: Mapping[str, Any] | None = None,
) -> tuple[Path, Path]:
    ckpt = Path(checkpoint_path)
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(ckpt))
    vec_path: Path | None = None
    if vec_normalize is not None:
        vec_path = ckpt.with_name(f"{ckpt.stem}.vec_normalize.json")
        save_vec_normalize_stats(vec_normalize, vec_path)
    algo_name = (
        _sb3_model_algorithm_name(model) if algorithm is None else str(algorithm).strip().upper()
    )
    manifest_path = write_checkpoint_manifest(
        ckpt,
        framework="sb3",
        algorithm=algo_name,
        task=task,
        robot=robot,
        config=config,
        executor_action_contract=executor_action_contract,
        vec_normalize_path=vec_path,
        servo_lag=servo_lag,
        collision_sensitivity=collision_sensitivity,
        env_contract=env_contract,
    )
    return ckpt, manifest_path


def validate_and_load_sb3_checkpoint(
    checkpoint_path: str | Path,
    *,
    env: Any = None,
    device: Any = "cpu",
) -> tuple[BaseAlgorithm, dict[str, Any] | None, CheckpointManifest]:
    ckpt = Path(checkpoint_path)
    manifest = load_checkpoint_manifest(ckpt, verify_hashes=True)
    if manifest.framework != "sb3":
        raise ArtifactError(
            f"checkpoint {ckpt} is framework={manifest.framework!r}, expected 'sb3'"
        )
    algo_cls = resolve_sb3_algorithm(manifest.algorithm or "PPO")
    vec_stats: dict[str, Any] | None = None
    if manifest.vec_normalize_file is not None:
        vec_stats = load_vec_normalize_stats(ckpt.parent / manifest.vec_normalize_file)
    model = algo_cls.load(str(ckpt), env=env, device=device)
    if vec_stats is not None:
        validate_vec_normalize_stats_for_space(vec_stats, model.observation_space)
    return model, vec_stats, manifest


def build_sb3_ppo_model(
    train_cfg: Mapping[str, Any],
    *,
    env: Any,
    num_envs: int,
    device: Any,
    tensorboard_log: str | None = None,
) -> PPO:
    ppo_cfg = train_cfg["ppo"]
    n_steps = int(train_cfg["n_steps"])
    total_rollout = int(num_envs) * n_steps
    batch_size = int(train_cfg.get("batch_size", max(1, total_rollout // 4)))
    if batch_size < 1 or batch_size > total_rollout or total_rollout % batch_size != 0:
        target = max(1, total_rollout // max(1, int(train_cfg.get("num_mini_batches", 4))))
        while target > 1 and total_rollout % target != 0:
            target -= 1
        batch_size = max(1, target)

    act_name = str(train_cfg.get("activation", "elu")).strip().lower()
    if act_name not in _ACTIVATION_MAP:
        raise ValueError(f"unsupported activation {act_name!r}")
    policy_kwargs: dict[str, Any] = {
        "activation_fn": _ACTIVATION_MAP[act_name],
        "net_arch": list(train_cfg.get("net_arch", [256, 256, 128])),
    }
    if "log_std_init" in train_cfg:
        policy_kwargs["log_std_init"] = float(train_cfg["log_std_init"])
    return PPO(
        "MlpPolicy",
        env,
        learning_rate=float(ppo_cfg["learning_rate"]),
        n_steps=n_steps,
        batch_size=batch_size,
        n_epochs=int(ppo_cfg["n_epochs"]),
        gamma=float(ppo_cfg["gamma"]),
        gae_lambda=float(ppo_cfg["gae_lambda"]),
        clip_range=float(ppo_cfg["clip_range"]),
        ent_coef=float(ppo_cfg["ent_coef"]),
        vf_coef=float(ppo_cfg["vf_coef"]),
        max_grad_norm=float(ppo_cfg["max_grad_norm"]),
        target_kl=ppo_cfg.get("target_kl"),
        policy_kwargs=policy_kwargs,
        tensorboard_log=tensorboard_log,
        seed=int(train_cfg["seed"]),
        device=device,
        verbose=0,
    )


class IterationTimingCallback(BaseCallback):
    """Per-iteration collection vs learning timer for controlled benchmarks."""

    def __init__(self) -> None:
        super().__init__(verbose=0)
        self.iterations: list[dict[str, float]] = []
        self._rollout_start: float | None = None
        self._learn_start: float | None = None
        self._cur_collect_s = 0.0
        self._cur_learn_s = 0.0

    def _on_rollout_start(self) -> None:
        now = time.perf_counter()
        if self._learn_start is not None:
            self._cur_learn_s += max(0.0, now - self._learn_start)
            self._learn_start = None
        self._rollout_start = now

    def _on_step(self) -> bool:
        return True

    def _on_rollout_end(self) -> None:
        now = time.perf_counter()
        if self._rollout_start is not None:
            self._cur_collect_s += max(0.0, now - self._rollout_start)
            self._rollout_start = None
        if self.iterations or self._cur_collect_s > 0.0:
            self.iterations.append(
                {
                    "collection_s": self._cur_collect_s,
                    "learning_s": self._cur_learn_s,
                }
            )
            self._cur_collect_s = 0.0
            self._cur_learn_s = 0.0
        self._learn_start = now

    def _on_training_end(self) -> None:
        if self._learn_start is not None and self.iterations:
            self.iterations[-1]["learning_s"] += max(0.0, time.perf_counter() - self._learn_start)
            self._learn_start = None


def sb3_inference_policy(
    model: BaseAlgorithm,
    *,
    device: Any,
    vec_normalize: Mapping[str, Any] | VecNormalize | None = None,
    deterministic: bool = True,
    obs_key: str | None = None,
) -> Callable[[Any], torch.Tensor]:
    """Adapt an SB3 policy to accept pure Tensor / Mapping observations."""

    def _policy(obs: Any) -> torch.Tensor:
        obs_np = _to_numpy_obs(_extract_obs(obs, obs_key))
        if vec_normalize is not None:
            obs_np = normalize_obs_with_stats(obs_np, vec_normalize)
        actions_np, _ = model.predict(obs_np, deterministic=deterministic)
        return torch.as_tensor(
            np.ascontiguousarray(actions_np, dtype=np.float32), device=device, dtype=torch.float32
        )

    return _policy


__all__ = [
    "IterationTimingCallback",
    "SB3_ALGORITHMS",
    "SB3_TRAINABLE_ALGORITHMS",
    "Sb3VecEnvWrapper",
    "apply_vec_normalize_stats",
    "build_sb3_ppo_model",
    "load_vec_normalize_stats",
    "normalize_obs_with_stats",
    "resolve_sb3_algorithm",
    "save_sb3_checkpoint",
    "save_vec_normalize_stats",
    "sb3_inference_policy",
    "validate_and_load_sb3_checkpoint",
    "validate_vec_normalize_stats_for_space",
]
