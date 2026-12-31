# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, UFACTORY Inc.
"""Framework-agnostic RL environment protocol and thin RSL-RL / SB3 adapters.

Kept contract-compatible with ``ufactory_genesis/ufactory/training/`` so MuJoCo
and Genesis environments can be compared under identical wrapper, observation,
action, normalization, and evaluation contracts.
"""

from .artifacts import (
    ArtifactError,
    CheckpointManifest,
    compute_file_sha256,
    load_checkpoint_manifest,
    write_checkpoint_manifest,
)
from .env_protocol import (
    SB3_ALGORITHMS,
    SB3_TRAINABLE_ALGORITHMS,
    SUPPORTED_FRAMEWORKS,
    TERMINAL_OBS_ENV_IDS_KEY,
    TERMINAL_OBSERVATIONS_KEY,
    BatchedEnvProtocol,
    env_action_bounds,
    normalize_framework_name,
    resolve_action_bounds,
    validate_batched_env,
)
from .pick_place_config import (
    PICK_PLACE_ACTION_CONTRACT,
    PICK_PLACE_CONTROL,
    PICK_PLACE_ENV_VERSION,
    PICK_PLACE_NUM_ACTIONS,
    PICK_PLACE_NUM_OBS,
    PICK_PLACE_ROBOT,
)
from .reach_config import (
    REACH_ENV_VERSION,
    REACH_RL_ROBOTS,
    REACH_ROBOT_DEFAULTS,
    REACH_SUCCESS_DISTANCE_M,
    effective_max_joint_delta_rad,
    resolve_reach_robot_defaults,
)
from .reach_evaluation import evaluate_fixed_targets, sample_reach_targets, summarize_reach_reports

__all__ = [
    "ArtifactError",
    "BatchedEnvProtocol",
    "CheckpointManifest",
    "PICK_PLACE_ACTION_CONTRACT",
    "PICK_PLACE_CONTROL",
    "PICK_PLACE_ENV_VERSION",
    "PICK_PLACE_NUM_ACTIONS",
    "PICK_PLACE_NUM_OBS",
    "PICK_PLACE_ROBOT",
    "REACH_ENV_VERSION",
    "REACH_ROBOT_DEFAULTS",
    "REACH_RL_ROBOTS",
    "REACH_SUCCESS_DISTANCE_M",
    "SB3_ALGORITHMS",
    "SB3_TRAINABLE_ALGORITHMS",
    "SUPPORTED_FRAMEWORKS",
    "TERMINAL_OBSERVATIONS_KEY",
    "TERMINAL_OBS_ENV_IDS_KEY",
    "compute_file_sha256",
    "effective_max_joint_delta_rad",
    "env_action_bounds",
    "evaluate_fixed_targets",
    "load_checkpoint_manifest",
    "normalize_framework_name",
    "resolve_action_bounds",
    "resolve_reach_robot_defaults",
    "sample_reach_targets",
    "summarize_reach_reports",
    "validate_batched_env",
    "write_checkpoint_manifest",
]
