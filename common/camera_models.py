# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, UFACTORY Inc.
"""Camera & bracket MJCF model resolution and scene composition from ``ufactory_mujoco``."""

from __future__ import annotations

import os
import re
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from ufactory_mujoco.compose import resolve_model_path

from common.paths import BUILD_DIR

DEFAULT_CAMERA_MODEL = "auto"
CANONICAL_CAMERA_MODELS = (
    "d435",
    "gemini_305",
    "d405",
    "zed_x_nano",
    "camera_stand",
    "none",
)
CAMERA_MODEL_CHOICES = (
    "auto",
    "d435",
    "d435i",
    "gemini_305",
    "gemini305",
    "d405",
    "zed_x_nano",
    "camera_stand",
    "none",
)

_CAMERA_MODEL_ALIASES: dict[str, str] = {
    "d435i": "d435",
    "gemini305": "gemini_305",
}
_TYPE_TO_DEFAULT_MODEL: dict[str, str] = {
    "realsense": "d435",
    "orbbec": "gemini_305",
}
_ROBOT_MODEL_NAME: dict[str, str] = {
    "d435": "xarm6_with_gripper_and_d435",
    "gemini_305": "xarm6_with_gripper_and_gemini_305",
    "d405": "xarm6_with_gripper_and_d405",
    "zed_x_nano": "xarm6_with_gripper_and_zed_x_nano",
    "none": "xarm6_with_gripper",
}

_INCLUDE_RE = re.compile(
    r'(<include\s+file=")([^"]*xarm6_with_gripper[^"]*\.xml)(")',
)
_MUJOCO_OPEN_RE = re.compile(r"(<mujoco\b[^>]*>)")

STAND_STANDARD_QUAT = np.array([np.sqrt(0.5), np.sqrt(0.5), 0.0, 0.0], dtype=np.float64)
STAND_YAW180_QUAT = np.array([0.0, 0.0, np.sqrt(0.5), np.sqrt(0.5)], dtype=np.float64)


def resolve_camera_model(
    camera_type: str = "realsense",
    camera_model: str | None = DEFAULT_CAMERA_MODEL,
) -> str:
    """Resolve ``camera.type`` and ``camera.model`` into a canonical model identifier."""
    if camera_model is not None and not isinstance(camera_model, str):
        raise ValueError(f"Unsupported camera model: {camera_model!r}")
    if not isinstance(camera_type, str):
        raise ValueError(f"Unsupported camera type: {camera_type!r}")
    raw = (DEFAULT_CAMERA_MODEL if camera_model is None else camera_model).strip().lower()
    if not raw:
        raw = DEFAULT_CAMERA_MODEL
    canonical = _CAMERA_MODEL_ALIASES.get(raw, raw)
    if canonical == DEFAULT_CAMERA_MODEL:
        cam_type = camera_type.strip().lower()
        if cam_type not in _TYPE_TO_DEFAULT_MODEL:
            raise ValueError(f"Unsupported camera type: {camera_type!r}")
        return _TYPE_TO_DEFAULT_MODEL[cam_type]
    if canonical not in CANONICAL_CAMERA_MODELS:
        raise ValueError(
            f"Unsupported camera model: {camera_model!r}; choose from {CAMERA_MODEL_CHOICES}"
        )
    return canonical


def _write_if_changed(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and path.read_text(encoding="utf-8") == content:
        return
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = fh.name
            fh.write(content)
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        raise


def _strip_prefixed_elements(parent: ET.Element, prefix: str) -> None:
    for child in list(parent):
        if child.attrib.get("name", "").startswith(prefix):
            parent.remove(child)
        else:
            _strip_prefixed_elements(child, prefix)


def _cached_upstream_robot_xml(model_name: str) -> Path:
    src = resolve_model_path(model_name, scene=False)
    out = BUILD_DIR / "_scenes" / "_robots" / f"{model_name}.xml"
    _write_if_changed(out, src.read_text(encoding="utf-8"))
    return out


def _build_camera_stand_only_robot_xml() -> Path:
    src = resolve_model_path(_ROBOT_MODEL_NAME["d435"], scene=False)
    tree = ET.parse(src)
    root = tree.getroot()
    root.attrib["model"] = "xarm6_with_gripper_and_camera_stand"
    _strip_prefixed_elements(root, "d435_")
    ET.indent(tree, space="  ")
    content = ET.tostring(root, encoding="unicode") + "\n"
    out = BUILD_DIR / "_scenes" / "_robots" / "xarm6_with_gripper_and_camera_stand.xml"
    _write_if_changed(out, content)
    return out


def resolve_robot_xml_for_camera(resolved_model: str) -> Path:
    """Return a cached robot MJCF assembled via ``ufactory_mujoco.compose`` for ``resolved_model``."""
    canonical = resolve_camera_model(camera_model=resolved_model)
    if canonical == "camera_stand":
        return _build_camera_stand_only_robot_xml()
    return _cached_upstream_robot_xml(_ROBOT_MODEL_NAME[canonical])


def _ensure_assets_symlink(link_path: Path, target_dir: Path) -> None:
    if not target_dir.is_dir() or link_path.resolve() == target_dir.resolve():
        return
    rel_target = Path(os.path.relpath(target_dir, link_path.parent))
    if link_path.is_symlink():
        if link_path.resolve() == target_dir.resolve():
            return
        link_path.unlink()
    elif link_path.exists():
        raise FileExistsError(f"Expected symlink at {link_path}, found existing non-symlink")
    link_path.symlink_to(rel_target)


def resolve_task_scene(
    base_scene: str | Path,
    *,
    camera_type: str = "realsense",
    camera_model: str | None = DEFAULT_CAMERA_MODEL,
) -> Path:
    """Compose a task scene XML whose robot include matches the configured camera/bracket model.

    Accepts either a robot-free task template (``examples/<task>/scene.xml``) or an already
    composed scene under ``build/_scenes/<task>/``. Deterministic composed scenes are cached
    under ``build/_scenes/<task>/scene_<model>.xml`` with a symlink to the task's ``assets/``.
    """
    base = Path(base_scene).resolve()
    if not base.is_file():
        raise FileNotFoundError(f"Base scene XML not found: {base}")
    resolved = resolve_camera_model(camera_type, camera_model)
    robot_xml = resolve_robot_xml_for_camera(resolved)

    text = base.read_text(encoding="utf-8")
    match = _INCLUDE_RE.search(text)
    if match is not None:
        current_include = (base.parent / match.group(2)).resolve()
        if current_include == robot_xml.resolve():
            return base

    out_dir = BUILD_DIR / "_scenes" / base.parent.name
    out_dir.mkdir(parents=True, exist_ok=True)
    if out_dir.resolve() != base.parent.resolve():
        _ensure_assets_symlink(out_dir / "assets", base.parent / "assets")
    rel_robot = Path(os.path.relpath(robot_xml, out_dir)).as_posix()
    if match is not None:
        updated_text = _INCLUDE_RE.sub(
            lambda m: f"{m.group(1)}{rel_robot}{m.group(3)}", text, count=1
        )
    else:
        open_match = _MUJOCO_OPEN_RE.search(text)
        if open_match is None:
            raise ValueError(f"Could not locate <mujoco> root element in {base}")
        updated_text = (
            text[: open_match.end()]
            + f'\n  <include file="{rel_robot}" />'
            + text[open_match.end() :]
        )
    out_scene = out_dir / f"scene_{resolved}.xml"
    _write_if_changed(out_scene, updated_text)
    return out_scene


def ensure_scene_resolved(scene: Any) -> Any:
    """Resolve a robot-free task template to its default composed scene; pass other inputs through."""
    if not isinstance(scene, (str, Path)):
        return scene
    path = Path(scene).resolve()
    if path.is_file() and _INCLUDE_RE.search(path.read_text(encoding="utf-8")) is None:
        return resolve_task_scene(path)
    return path


def apply_handeye_mount_to_model(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    handeye: dict[str, Any] | None,
    *,
    extra_data: mujoco.MjData | None = None,
) -> None:
    """Orient ``camera_stand`` (and attached camera body) to match hand-eye ``+X`` / ``yaw180``."""
    if handeye is None:
        return
    stand_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "camera_stand")
    if stand_id < 0:
        return
    x_fc = np.asarray(handeye["extrinsics"]["X_flange_cam"], dtype=np.float64)
    desired_quat = STAND_YAW180_QUAT if float(x_fc[0, 3]) < 0.0 else STAND_STANDARD_QUAT
    if not np.allclose(model.body_quat[stand_id], desired_quat, atol=1e-7):
        model.body_quat[stand_id] = desired_quat
        mujoco.mj_setConst(model, data)
        mujoco.mj_forward(model, data)
        if extra_data is not None:
            mujoco.mj_forward(model, extra_data)
