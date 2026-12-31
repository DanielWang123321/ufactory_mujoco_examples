# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, UFACTORY Inc.
"""Shared offline test helpers (synthetic per-unit kinematics calibration)."""

from __future__ import annotations

import atexit
import shutil
import tempfile
from pathlib import Path

import yaml
from ufactory_mujoco.calibration import (
    KinematicsCalibration,
    calibration_filename,
    load_kinematics_calibration,
)
from ufactory_mujoco.controller_fk import load_nominal_chain

SYNTHETIC_XARM5_SN = "XF130500TEST05"
SYNTHETIC_XARM6_SN = "XI130500TEST06"
SYNTHETIC_XARM7_SN = "XS130500TEST07"
SYNTHETIC_LITE6_SN = "LI100600TEST06"
SYNTHETIC_UF850_SN = "FX851000TEST50"

_SYNTHETIC_SNS = {
    "xarm5": SYNTHETIC_XARM5_SN,
    "xarm6": SYNTHETIC_XARM6_SN,
    "xarm7": SYNTHETIC_XARM7_SN,
    "lite6": SYNTHETIC_LITE6_SN,
    "uf850": SYNTHETIC_UF850_SN,
}
_SYNTHETIC_CALIB_DIR: Path | None = None
_SYNTHETIC_CALIB_CACHE: dict[tuple[str, str, bool], Path] = {}


def write_synthetic_calibration_yaml(
    dest_dir: Path,
    robot: str = "xarm6",
    *,
    serial_number: str | None = None,
    perturb: bool = True,
) -> Path:
    """Write a deterministic per-unit calibration YAML derived from the nominal MJCF chain."""
    chain = load_nominal_chain(robot)
    sn = serial_number or _SYNTHETIC_SNS[robot]
    origins = chain.origins.copy()
    if perturb:
        origins[0, 0] += 0.0012
        origins[0, 1] -= 0.0006
        origins[0, 4] += 0.0015
    joints: dict[str, dict[str, float]] = {}
    for idx, row in enumerate(origins, start=1):
        joints[f"joint{idx}"] = {
            axis: float(val)
            for axis, val in zip(("x", "y", "z", "roll", "pitch", "yaw"), row, strict=True)
        }
    payload = {
        "robot_key": f"{robot}_1305" if robot.startswith("xarm") else robot,
        "serial_number": sn,
        "units": {"position": "m", "angle": "rad"},
        "joints": joints,
    }
    dest_dir.mkdir(parents=True, exist_ok=True)
    out_path = dest_dir / calibration_filename(robot, sn)
    out_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return out_path


def synthetic_calibration_path(
    robot: str = "xarm6",
    *,
    serial_number: str | None = None,
    perturb: bool = True,
) -> Path:
    """Return a cached synthetic calibration YAML inside an auto-cleaned temp directory."""
    global _SYNTHETIC_CALIB_DIR
    sn = serial_number or _SYNTHETIC_SNS[robot]
    key = (robot, sn, bool(perturb))
    cached = _SYNTHETIC_CALIB_CACHE.get(key)
    if cached is not None and cached.is_file():
        return cached
    if _SYNTHETIC_CALIB_DIR is None:
        _SYNTHETIC_CALIB_DIR = Path(tempfile.mkdtemp(prefix="ufactory_mujoco_examples_calibs_"))
        atexit.register(shutil.rmtree, _SYNTHETIC_CALIB_DIR, ignore_errors=True)
    subdir = _SYNTHETIC_CALIB_DIR / ("perturbed" if perturb else "nominal")
    path = write_synthetic_calibration_yaml(subdir, robot, serial_number=sn, perturb=perturb)
    _SYNTHETIC_CALIB_CACHE[key] = path
    return path


def load_synthetic_calibration(
    robot: str = "xarm6",
    *,
    serial_number: str | None = None,
    perturb: bool = True,
) -> KinematicsCalibration:
    """Load and validate a deterministic synthetic calibration for offline tests."""
    path = synthetic_calibration_path(robot, serial_number=serial_number, perturb=perturb)
    return load_kinematics_calibration(path, robot=robot)
