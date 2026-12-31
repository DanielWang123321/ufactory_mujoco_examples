# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, UFACTORY Inc.
"""Repository paths, default calibration files, and the ``ufactory_mujoco`` import bootstrap.

This module only depends on the standard library so it can be imported before any
third-party package (see ``common/__init__.py`` and ``examples/__init__.py``).
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = REPO_ROOT.parent

# Upstream package location: explicit env override, installed package, or sibling checkout.
_ENV_UPSTREAM_ROOT = os.environ.get("UFACTORY_MUJOCO_ROOT", "").strip()
UFACTORY_MUJOCO_ROOT = (
    Path(_ENV_UPSTREAM_ROOT).expanduser().resolve()
    if _ENV_UPSTREAM_ROOT
    else WORKSPACE_ROOT / "ufactory_mujoco"
)

DEFAULT_ROBOT_IP = "192.168.1.60"

# Calibration defaults; local per-robot files are ignored (see calibration/README.md).
CALIBRATION_DIR = REPO_ROOT / "calibration"
ORBBEC_HANDEYE_YAML = CALIBRATION_DIR / "eye_in_hand.yaml"
DEFAULT_HANDEYE_YAML = CALIBRATION_DIR / "eye_in_hand.d435.yaml"

# Sample hand-eye file used by the tests (no hardware needed).
SAMPLE_HANDEYE_YAML = CALIBRATION_DIR / "eye_in_hand.example.yaml"

BUILD_DIR = REPO_ROOT / "build"


def default_handeye_path(camera_type: str = "realsense") -> Path:
    """Select the installed hand-eye file for the requested camera family."""
    if camera_type == "realsense":
        return DEFAULT_HANDEYE_YAML
    if camera_type == "orbbec":
        return ORBBEC_HANDEYE_YAML
    raise ValueError(f"Unsupported camera type: {camera_type!r}")


def ensure_ufactory_mujoco() -> None:
    """Make ``ufactory_mujoco`` importable via ``UFACTORY_MUJOCO_ROOT``, installed package, or sibling checkout."""
    env_root = os.environ.get("UFACTORY_MUJOCO_ROOT", "").strip()
    if env_root:
        root_path = Path(env_root).expanduser().resolve()
        root = str(root_path)
        if root_path.is_dir() and root not in sys.path:
            sys.path.insert(0, root)
        return
    if importlib.util.find_spec("ufactory_mujoco") is not None:
        return
    sibling = WORKSPACE_ROOT / "ufactory_mujoco"
    root = str(sibling)
    if sibling.is_dir() and root not in sys.path:
        sys.path.insert(0, root)


def upstream_models_root() -> Path:
    """Return the active ``ufactory_mujoco`` atomic models directory."""
    ensure_ufactory_mujoco()
    from ufactory_mujoco.robots import MODELS_ROOT

    return Path(MODELS_ROOT)


def resolve_repo_path(value: str | Path) -> Path:
    """Resolve a user/config path: relative paths that do not exist in the current directory
    are taken relative to the repository root."""
    path = Path(value).expanduser()
    if not path.is_absolute() and not path.exists():
        return (REPO_ROOT / path).resolve()
    return path
