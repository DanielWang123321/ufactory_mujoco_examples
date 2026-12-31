# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, UFACTORY Inc.
"""Batched MuJoCo Reach v3 environment implementing BatchedEnvProtocol.

Contract (exact match to ufactory_genesis_examples/examples/rl/reach/env.py):
- Observation (3 * dof + 6):
    joint_pos (dof) + joint_vel (dof) + ee_pos (3)
    + (target_pos - ee_pos) (3) + (position_command - joint_pos) (dof)
- Action (dof):
    normalized joint-position increments clipped by action_scale/action_clip
    and servo_speed_rad_s * ctrl_dt.
- Success: ||target_pos - ee_pos|| < 0.005 m (5 mm).
- step() returns 5-tuple (obs, rewards, terminated, truncated, extras).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from ufactory_mujoco.joint_dynamics import DEFAULT_JOINT_DYNAMICS, JointDynamicsSelection
from ufactory_mujoco.servo_lag import ServoLagConfig

from examples.rl.core.batched_mujoco import BatchedArmSimulator, GravityMode, normalize_env_indices
from examples.rl.training.env_protocol import (
    TERMINAL_OBS_ENV_IDS_KEY,
    TERMINAL_OBSERVATIONS_KEY,
)
from examples.rl.training.reach_config import (
    REACH_ENV_VERSION,
    REACH_SUCCESS_DISTANCE_M,
    effective_max_joint_delta_rad,
    resolve_reach_robot_defaults,
)


class MuJoCoReachEnv:
    """Contract-compatible batched MuJoCo Reach environment."""

    def __init__(
        self,
        robot: str = "xarm6",
        *,
        num_envs: int = 512,
        device: str | torch.device = "cpu",
        ctrl_dt: float = 0.02,
        sim_rate_hz: float = 250.0,
        substeps: int = 1,
        episode_length_s: float = 5.0,
        action_scale: float = 0.05,
        action_clip: float = 1.0,
        servo_speed_rad_s: float = 0.5,
        success_distance_m: float = REACH_SUCCESS_DISTANCE_M,
        reward_cfg: dict[str, float] | None = None,
        nthread: int | None = None,
        gravity_mode: GravityMode = "gravcomp",
        joint_dynamics: JointDynamicsSelection | None = DEFAULT_JOINT_DYNAMICS,
        servo_lag: ServoLagConfig | str | None = None,
        collision_sensitivity: int = 0,
        seed: int = 7,
    ) -> None:
        if not math.isfinite(float(success_distance_m)) or float(success_distance_m) <= 0.0:
            raise ValueError(
                f"reach success_distance_m must be finite and > 0, got {success_distance_m!r}"
            )
        if int(substeps) < 1:
            raise ValueError(f"substeps must be >= 1, got {substeps!r}")
        defaults = resolve_reach_robot_defaults(robot)
        self.robot = str(robot).strip().lower().removesuffix("_1305")
        self.num_envs = int(num_envs)
        self.device = torch.device(device)
        self.ctrl_dt = float(ctrl_dt)
        self.sim_rate_hz = float(sim_rate_hz)
        self.tick_dt = 1.0 / self.sim_rate_hz
        self.n_servo_ticks = max(1, int(round(self.ctrl_dt / self.tick_dt)))
        self.substeps = int(substeps)
        self.sim_dt = self.tick_dt / self.substeps
        self.n_phys_steps = self.n_servo_ticks * self.substeps
        self.max_episode_length = math.ceil(float(episode_length_s) / self.ctrl_dt)
        self.action_scale = float(action_scale)
        self.action_clip = float(action_clip)
        self.action_bounds = (-self.action_clip, self.action_clip)
        self.servo_speed_rad_s = float(servo_speed_rad_s)
        self.max_joint_delta_rad = effective_max_joint_delta_rad(
            action_scale=self.action_scale,
            action_clip=self.action_clip,
            ctrl_dt=self.ctrl_dt,
            servo_speed_rad_s=self.servo_speed_rad_s,
        )
        self.success_distance_m = float(success_distance_m)
        self.render_mode = None

        self.sim = BatchedArmSimulator(
            self.robot,
            num_envs=self.num_envs,
            sim_dt=self.sim_dt,
            servo_dt=self.tick_dt,
            nthread=nthread,
            gravity_mode=gravity_mode,
            joint_dynamics=joint_dynamics,
            servo_lag=servo_lag,
            collision_sensitivity=collision_sensitivity,
        )
        self.dof = self.sim.dof
        self.num_actions = self.dof
        self.num_obs = self.dof * 3 + 6
        self.num_privileged_obs = None
        self.default_qpos_np = np.asarray(defaults.default_qpos, dtype=np.float64)
        self.target_lower_np = np.asarray(defaults.target_pos_lower, dtype=np.float64)
        self.target_upper_np = np.asarray(defaults.target_pos_upper, dtype=np.float64)
        self.joint_lower_np = self.sim.joint_lower
        self.joint_upper_np = self.sim.joint_upper

        self.rng = np.random.default_rng(int(seed))
        self.position_command_np = np.broadcast_to(
            self.default_qpos_np[None, :], (self.num_envs, self.dof)
        ).copy()
        self.target_pos_np = np.zeros((self.num_envs, 3), dtype=np.float64)
        self.episode_length_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.int32)

        raw_reward = dict(reward_cfg or {"reach": 1.0, "action_penalty": 0.001, "success": 2.0})
        self.reward_scales = {
            name: float(val) if name == "success" else float(val) * self.ctrl_dt
            for name, val in raw_reward.items()
        }
        self.episode_sums = {
            name: torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
            for name in self.reward_scales
        }
        self.metric_sums = {
            name: torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
            for name in ("action_saturation_rate", "command_tracking_error_rad")
        }
        self.metric_steps = torch.zeros(self.num_envs, device=self.device, dtype=torch.int32)
        self.extras: dict[str, Any] = {}
        self.cfg: dict[str, Any] = {
            "task_name": "reach",
            "env_version": REACH_ENV_VERSION,
            "robot": self.robot,
            "num_envs": self.num_envs,
            "num_obs": self.num_obs,
            "num_actions": self.num_actions,
            "ctrl_dt": self.ctrl_dt,
            "sim_rate_hz": self.sim_rate_hz,
            "tick_dt": self.tick_dt,
            "n_servo_ticks": self.n_servo_ticks,
            "substeps": self.substeps,
            "n_phys_steps": self.n_phys_steps,
            "episode_length_s": float(episode_length_s),
            "success_distance_m": self.success_distance_m,
            "action_scale": self.action_scale,
            "action_clip": self.action_clip,
            "servo_speed_rad_s": self.servo_speed_rad_s,
            "max_joint_delta_rad": self.max_joint_delta_rad,
            "target_pos_lower": list(defaults.target_pos_lower),
            "target_pos_upper": list(defaults.target_pos_upper),
            "requested_gravity_mode": self.sim.requested_gravity_mode,
            "gravity_mode": self.sim.gravity_mode,
            "nthread": self.sim.nthread,
            "servo_lag": self.sim.servo_lag_config.as_dict(),
            "collision_sensitivity": self.sim.collision_sensitivity,
        }
        self.reset()

    def set_targets(self, targets: torch.Tensor | np.ndarray) -> None:
        arr = (
            targets.detach().cpu().numpy()
            if isinstance(targets, torch.Tensor)
            else np.asarray(targets)
        )
        if arr.shape != (self.num_envs, 3):
            raise ValueError(f"targets must have shape ({self.num_envs}, 3), got {arr.shape}")
        self.target_pos_np[:] = arr.astype(np.float64)

    def reset(self) -> tuple[torch.Tensor, dict[str, Any]]:
        self.reset_idx(np.arange(self.num_envs, dtype=np.intp))
        self.extras = {}
        return self.get_observations(), self.extras

    def reset_idx(self, envs_idx: np.ndarray | torch.Tensor) -> None:
        idx = normalize_env_indices(envs_idx, self.num_envs)
        if idx.size == 0:
            return
        self.sim.reset(self.default_qpos_np, envs_idx=idx)
        self.position_command_np[idx] = self.default_qpos_np
        sampled = self.rng.random((idx.size, 3))
        self.target_pos_np[idx] = self.target_lower_np + sampled * (
            self.target_upper_np - self.target_lower_np
        )

        idx_t = torch.as_tensor(idx, device=self.device, dtype=torch.long)
        self.episode_length_buf[idx_t] = 0
        self.metric_steps[idx_t] = 0
        for buf in self.episode_sums.values():
            buf[idx_t] = 0.0
        for buf in self.metric_sums.values():
            buf[idx_t] = 0.0

    def get_observations(self) -> torch.Tensor:
        q = self.sim.get_joint_positions()
        qd = self.sim.get_joint_velocities()
        ee = self.sim.get_ee_positions()
        obs_np = np.concatenate(
            [q, qd, ee, self.target_pos_np - ee, self.position_command_np - q],
            axis=-1,
        ).astype(np.float32, copy=False)
        return torch.as_tensor(obs_np, device=self.device, dtype=torch.float32)

    def get_privileged_observations(self) -> None:
        return None

    def step(
        self, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        if actions.shape != (self.num_envs, self.num_actions):
            raise ValueError(
                f"Action shape {tuple(actions.shape)} does not match ({self.num_envs}, {self.num_actions})"
            )
        if not torch.isfinite(actions).all():
            raise RuntimeError("policy emitted a non-finite action")

        act_np = actions.detach().to(device="cpu", dtype=torch.float64).numpy()
        self.episode_length_buf += 1
        joint_delta = np.clip(act_np / self.action_clip, -1.0, 1.0) * self.max_joint_delta_rad
        q_prev = self.position_command_np.copy()
        self.position_command_np = np.clip(
            self.position_command_np + joint_delta, self.joint_lower_np, self.joint_upper_np
        )
        self.sim.step_subticks(
            q_prev,
            self.position_command_np,
            n_ticks=self.n_servo_ticks,
            substeps=self.substeps,
        )

        q_np = self.sim.get_joint_positions()
        qd_np = self.sim.get_joint_velocities()
        ee_np = self.sim.get_ee_positions()
        dist_np = np.linalg.norm(self.target_pos_np - ee_np, axis=-1)
        success_np = dist_np < self.success_distance_m
        timeout_np = self.episode_length_buf.detach().cpu().numpy() >= self.max_episode_length
        terminated_np = success_np
        truncated_np = timeout_np & ~success_np

        reward_np = np.zeros(self.num_envs, dtype=np.float32)
        for name, scale in self.reward_scales.items():
            if name == "reach":
                raw = np.exp(-10.0 * dist_np)
            elif name == "action_penalty":
                # R01: match Genesis common.action_penalty (-sum(qd^2)) with positive reward config coefficient.
                raw = -np.sum(qd_np * qd_np, axis=-1)
            elif name == "success":
                raw = success_np.astype(np.float64)
            else:
                raise ValueError(f"unsupported reward term {name!r}")
            term = (raw * scale).astype(np.float32)
            reward_np += term
            self.episode_sums[name] += torch.as_tensor(
                term, device=self.device, dtype=torch.float32
            )

        sat_np = (np.abs(act_np) >= 0.99 * self.action_clip).mean(axis=-1).astype(np.float32)
        trk_np = np.abs(self.position_command_np - q_np).mean(axis=-1).astype(np.float32)
        self.metric_steps += 1
        self.metric_sums["action_saturation_rate"] += torch.as_tensor(sat_np, device=self.device)
        self.metric_sums["command_tracking_error_rad"] += torch.as_tensor(
            trk_np, device=self.device
        )

        obs_pre = np.concatenate(
            [q_np, qd_np, ee_np, self.target_pos_np - ee_np, self.position_command_np - q_np],
            axis=-1,
        ).astype(np.float32, copy=False)

        reward_t = torch.as_tensor(reward_np, device=self.device, dtype=torch.float32)
        terminated_t = torch.as_tensor(terminated_np, device=self.device, dtype=torch.bool)
        truncated_t = torch.as_tensor(truncated_np, device=self.device, dtype=torch.bool)
        done_idx_np = np.flatnonzero(terminated_np | truncated_np)

        if done_idx_np.size > 0:
            done_idx_t = torch.as_tensor(done_idx_np, device=self.device, dtype=torch.long)
            done_dist_t = torch.as_tensor(
                dist_np[done_idx_np], device=self.device, dtype=torch.float32
            )
            done_succ_t = torch.as_tensor(
                success_np[done_idx_np], device=self.device, dtype=torch.bool
            )
            ep_info: dict[str, Any] = {
                "success_rate": done_succ_t.float(),
                "final_dist_m": done_dist_t,
                "elapsed_s": self.episode_length_buf[done_idx_t].float() * self.ctrl_dt,
            }
            for name, values in self.episode_sums.items():
                ep_info[f"reward/{name}"] = values[done_idx_t].detach().clone()
            denom = self.metric_steps[done_idx_t].clamp_min(1).float()
            for name, values in self.metric_sums.items():
                ep_info[name] = (values[done_idx_t] / denom).detach().clone()
            if self.sim.collision_sensitivity > 0:
                ep_info["c31_triggers"] = torch.as_tensor(
                    self.sim.collision_trigger_count[done_idx_np],
                    device=self.device,
                    dtype=torch.float32,
                )
            self.extras = {
                "episode": ep_info,
                "reach_done_envs_idx": done_idx_t,
                "reach_done_distance_m": done_dist_t,
                "reach_done_success": done_succ_t,
                "reach_done_steps": self.episode_length_buf[done_idx_t].detach().clone(),
                TERMINAL_OBSERVATIONS_KEY: torch.as_tensor(
                    obs_pre[done_idx_np], device=self.device
                ),
                TERMINAL_OBS_ENV_IDS_KEY: done_idx_t,
            }
            self.reset_idx(done_idx_np)
            obs_out = self.get_observations()
        else:
            self.extras = {"episode": {}}
            obs_out = torch.as_tensor(obs_np_safe(obs_pre), device=self.device, dtype=torch.float32)

        return obs_out, reward_t, terminated_t, truncated_t, self.extras

    def close(self) -> None:
        self.sim.close()


def obs_np_safe(arr: np.ndarray) -> np.ndarray:
    return arr


def build_reach_env_from_cfg(
    robot: str,
    env_cfg: dict[str, Any],
    *,
    num_envs: int,
    device: str | torch.device,
    reward_cfg: dict[str, float] | None = None,
    gravity_mode: GravityMode | None = None,
    servo_lag: ServoLagConfig | str | None = None,
    collision_sensitivity: int | None = None,
    nthread: int | None = None,
    substeps: int | None = None,
    seed: int = 7,
) -> MuJoCoReachEnv:
    """Construct ``MuJoCoReachEnv`` consistently from ``train_config.yaml`` or saved ``config.yaml`` env section."""
    raw_lag = env_cfg.get("servo_lag")
    if servo_lag is None:
        if isinstance(raw_lag, dict):
            mode = str(raw_lag.get("mode", "off"))
            if mode == "off":
                resolved_lag: ServoLagConfig | str | None = None
            else:
                resolved_lag = ServoLagConfig(
                    mode=mode,  # type: ignore[arg-type]
                    delay_ms=None
                    if raw_lag.get("delay_ms") is None
                    else tuple(float(v) for v in raw_lag["delay_ms"]),
                    lpf_tau_ms=(
                        None
                        if raw_lag.get("lpf_tau_ms") is None
                        else tuple(float(v) for v in raw_lag["lpf_tau_ms"])
                    ),
                    compensate_pd_lag=bool(raw_lag.get("compensate_pd_lag", True)),
                    pd_tau_s=None
                    if raw_lag.get("pd_tau_s") is None
                    else tuple(float(v) for v in raw_lag["pd_tau_s"]),
                    interp=str(raw_lag.get("interp", "linear")),  # type: ignore[arg-type]
                    nsample_margin=int(raw_lag.get("nsample_margin", 2)),
                )
        elif isinstance(raw_lag, str):
            resolved_lag = None if raw_lag == "off" else raw_lag
        else:
            resolved_lag = None
    else:
        resolved_lag = None if servo_lag == "off" else servo_lag

    eff_gravity: GravityMode = (
        gravity_mode if gravity_mode is not None else str(env_cfg.get("gravity_mode", "gravcomp"))  # type: ignore[assignment]
    )
    eff_c31 = int(
        collision_sensitivity
        if collision_sensitivity is not None
        else env_cfg.get("collision_sensitivity", 0)
    )
    eff_threads = int(nthread if nthread is not None else env_cfg.get("nthread", 16))
    eff_substeps = int(substeps if substeps is not None else env_cfg.get("substeps", 1))
    return MuJoCoReachEnv(
        robot,
        num_envs=num_envs,
        device=device,
        ctrl_dt=float(env_cfg.get("ctrl_dt", 0.02)),
        sim_rate_hz=float(env_cfg.get("sim_rate_hz", 250.0)),
        substeps=eff_substeps,
        episode_length_s=float(env_cfg.get("episode_length_s", 5.0)),
        action_scale=float(env_cfg.get("action_scale", 0.05)),
        action_clip=float(env_cfg.get("action_clip", 1.0)),
        servo_speed_rad_s=float(env_cfg.get("servo_speed_rad_s", 0.5)),
        success_distance_m=float(env_cfg.get("success_distance_m", REACH_SUCCESS_DISTANCE_M)),
        reward_cfg=reward_cfg,
        nthread=eff_threads,
        gravity_mode=eff_gravity,
        servo_lag=resolved_lag,
        collision_sensitivity=eff_c31,
        seed=seed,
    )
