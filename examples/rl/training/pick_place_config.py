# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, UFACTORY Inc.
"""Pick-Place v5 contract constants aligned with ufactory_genesis/ufactory/training/pick_place_config.py."""

from __future__ import annotations

PICK_PLACE_ENV_VERSION = 5
PICK_PLACE_NUM_OBS = 70
PICK_PLACE_NUM_ACTIONS = 4
PICK_PLACE_CONTROL = "cartesian_and_g2_gap_increment"
PICK_PLACE_ACTION_CONTRACT = "cartesian_and_g2_gap_delta_v5"
PICK_PLACE_ROBOT = "xarm6"

# Fixed scene layout in robot-base coordinates (exact match to ufactory_genesis).
SPAWN_X, SPAWN_Y = 0.300, 0.000
SPAWN_XY_LOWER: tuple[float, float] = (0.300, -0.200)
SPAWN_XY_UPPER: tuple[float, float] = (0.500, 0.200)
TARGET_X, TARGET_Y = 0.300, 0.300
CUBE_SIZE = 0.030
CUBE_REST_Z = CUBE_SIZE / 2.0
OBJECT_MASS_KG = 0.017
SAFE_LIFT_Z = 0.080
PRE_LIFT_PAD_FLOOR_Z = 0.02908
TOUCHDOWN_REF_MARGIN_Z = 0.0022
HOME_EE_POS: tuple[float, float, float] = (0.30, 0.0, 0.30)
TABLE_SIZE: tuple[float, float, float] = (0.60, 0.90, 0.04)
TABLE_POS: tuple[float, float, float] = (0.35, 0.15, -0.02)
TARGET_PAD_SIZE: tuple[float, float, float] = (0.05, 0.05, 0.001)
TARGET_PAD_POS: tuple[float, float, float] = (TARGET_X, TARGET_Y, 0.0005)
WORKSPACE_LOWER: tuple[float, float, float] = (0.10, -0.35, -0.02)
WORKSPACE_UPPER: tuple[float, float, float] = (0.65, 0.35, 0.55)

# Default control / G2 / metric parameters.
GRIPPER_G2_OPEN_GAP_M = 0.084
CTRL_DT = 0.02
SIM_RATE_HZ = 250.0
SUBSTEPS = 2
EPISODE_LENGTH_S = 8.0
ACTION_SCALE = 0.005
ACTION_CLIP = 1.0
GAP_ACTION_SCALE = 0.003
SETPOINT_LEASH_M = 0.025
PRE_GRASP_GAP_M = 0.050
CLOSE_FLOOR_GAP_M = 0.012
G2_SPEED_PERCENT = 50.0
G2_FORCE_PERCENT = 50.0
# xArm6 default downward flange quaternion: xyzw=(1,0,0,0) == wxyz=(0,1,0,0)
GRIPPER_DOWN_QUAT_WXYZ: tuple[float, float, float, float] = (0.0, 1.0, 0.0, 0.0)
# Exact home pose in ufactory_mujoco for link6 at HOME_EE_POS=(0.30, 0.0, 0.30) with downward orientation.
HOME_Q_XARM6: tuple[float, ...] = (0.0, -0.526841, -0.402569, 0.0, 0.92941, 0.0)

TARGET_TOL_M = 0.020
DRAG_LIMIT_M = 0.010
TILT_LIMIT_DEG = 15.0
SUCCESS_HOLD_STEPS = 10
PLACE_CLEARANCE_M = 0.002
RELEASE_MAX_HEIGHT_M = 0.003
PRESS_LIMIT_M = 0.001
NEAR_TABLE_M = 0.020
MAX_NEAR_TABLE_DESCENT_M_S = 0.020
TABLE_OVERLOAD_MARGIN_N = 1.0
REWARD_GAMMA = 0.995
