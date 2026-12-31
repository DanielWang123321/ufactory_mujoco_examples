# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, UFACTORY Inc.
"""Reach v3 contract constants aligned with ufactory_genesis/assets/configs/runtime/tasks/reach.yaml."""

from __future__ import annotations

import math
from dataclasses import dataclass

REACH_ENV_VERSION = 3
REACH_SUCCESS_DISTANCE_M = 0.005
REACH_RL_ROBOTS: tuple[str, ...] = ("lite6", "xarm5", "xarm6", "xarm7", "uf850")


@dataclass(frozen=True)
class ReachRobotDefaults:
    default_qpos: tuple[float, ...]
    target_pos_lower: tuple[float, float, float]
    target_pos_upper: tuple[float, float, float]


# Exact values from ufactory_genesis/assets/configs/runtime/tasks/robots/*_reach.yaml
REACH_ROBOT_DEFAULTS: dict[str, ReachRobotDefaults] = {
    "lite6": ReachRobotDefaults(
        default_qpos=(0.0, 0.338839, 1.253953, 0.0, 0.915106, 0.0),
        target_pos_lower=(0.15, -0.20, 0.05),
        target_pos_upper=(0.35, 0.20, 0.35),
    ),
    "xarm5": ReachRobotDefaults(
        default_qpos=(0.0, -0.526841, -0.402569, 0.92941, 0.0),
        target_pos_lower=(0.15, -0.30, 0.05),
        target_pos_upper=(0.55, 0.30, 0.50),
    ),
    "xarm6": ReachRobotDefaults(
        default_qpos=(0.0, -0.526841, -0.402569, 0.0, 0.92941, 0.0),
        target_pos_lower=(0.15, -0.30, 0.05),
        target_pos_upper=(0.55, 0.30, 0.50),
    ),
    "xarm7": ReachRobotDefaults(
        default_qpos=(0.0, -0.491643, 0.0, 0.405552, 0.0, 0.897195, 0.0),
        target_pos_lower=(0.15, -0.30, 0.05),
        target_pos_upper=(0.55, 0.30, 0.50),
    ),
    "uf850": ReachRobotDefaults(
        default_qpos=(0.0, -0.079506, -0.37905, 0.0, -0.299544, 0.0),
        target_pos_lower=(0.15, -0.30, 0.05),
        target_pos_upper=(0.55, 0.30, 0.50),
    ),
}


def resolve_reach_robot_defaults(robot: str) -> ReachRobotDefaults:
    key = str(robot).strip().lower().removesuffix("_1305")
    if key not in REACH_ROBOT_DEFAULTS:
        raise ValueError(f"unsupported reach RL robot {robot!r}; expected one of {REACH_RL_ROBOTS}")
    return REACH_ROBOT_DEFAULTS[key]


def effective_max_joint_delta_rad(
    *,
    action_scale: float,
    action_clip: float,
    ctrl_dt: float | None = None,
    servo_speed_rad_s: float | None = None,
    max_joint_delta_rad: float | None = None,
) -> float:
    """Per-step joint increment limit after scaling and the servo speed cap."""
    values = [action_scale, action_clip, ctrl_dt, servo_speed_rad_s, max_joint_delta_rad]
    if any(value is not None and (not math.isfinite(value) or value <= 0.0) for value in values):
        raise ValueError("reach control limits must be finite and positive")
    candidates = [float(action_scale) * float(action_clip)]
    if ctrl_dt is not None and servo_speed_rad_s is not None:
        candidates.append(abs(float(servo_speed_rad_s)) * abs(float(ctrl_dt)))
    if max_joint_delta_rad is not None:
        candidates.append(abs(float(max_joint_delta_rad)))
    limit = min(candidates)
    if limit <= 0.0:
        raise ValueError(f"max joint delta must be positive, got {limit}")
    return float(limit)
