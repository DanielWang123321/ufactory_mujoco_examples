# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, UFACTORY Inc.
"""Contracts for upstream camera & bracket assets, per-config scene selection, and rendering."""

from __future__ import annotations

import importlib
import os
from pathlib import Path

import cv2
import mujoco
import numpy as np
import pytest
import yaml
from ufactory_mujoco.compose import initial_keyframe, load_model
from ufactory_mujoco.robots import WHEEL_EXCLUDED_CAMERAS, model_dir

from common.camera_models import (
    SUPPORTED_CAMERA_MODELS,
    apply_handeye_mount_to_model,
    resolve_camera_model,
    resolve_task_scene,
)
from common.cli import build_parser, resolve_run_options
from common.paths import BUILD_DIR, DEFAULT_HANDEYE_YAML, REPO_ROOT
from common.vision import load_handeye_calibration
from examples.obstacle_avoidance import obstacle_avoidance as oa_demo
from examples.obstacle_avoidance import planning as oa_planning

TASKS = ("pick_cup", "stack_cups", "screw_nut", "obstacle_avoidance")
UPSTREAM_PARTS = ("camera_stand", "d435", "gemini_305", "d405", "zed_x_nano")
CAM_NAMES = ("d435", "gemini_305", "d405", "zed_x_nano")
CAM_BODY_NAME = {
    "d435": "d435_body",
    "gemini_305": "gemini_305_body",
    "d405": "d405_body",
    "zed_x_nano": "zed_x_nano_body",
}
EXPECTED_STAND_MASS_KG = 0.048
EXPECTED_CAM_MASS_KG = {
    "d435": 0.075,
    "gemini_305": 0.068,
    "d405": 0.058,
    "zed_x_nano": 0.075,
}


def _is_wheel_excluded_and_missing(part: str) -> bool:
    """True when an upstream wheel-excluded camera mesh is absent (PyPI install without source checkout)."""
    return part in WHEEL_EXCLUDED_CAMERAS and not (model_dir(part) / f"{part}.xml").is_file()


def _reset_initial_pose(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """Reset to the model's collision-free initial keyframe while preserving free-body qpos0."""
    key_id = initial_keyframe(model)
    assert key_id >= 0
    free_qpos = [
        (
            int(model.jnt_qposadr[j]),
            model.qpos0[int(model.jnt_qposadr[j]) : int(model.jnt_qposadr[j]) + 7].copy(),
        )
        for j in range(model.njnt)
        if int(model.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE)
    ]
    mujoco.mj_resetDataKeyframe(model, data, key_id)
    for adr, q0 in free_qpos:
        data.qpos[adr : adr + 7] = q0
    mujoco.mj_forward(model, data)


def test_upstream_camera_assets_are_composed_without_local_copies():
    for entry in UPSTREAM_PARTS:
        if _is_wheel_excluded_and_missing(entry):
            continue
        resolved = model_dir(entry).resolve()
        assert (resolved / f"{entry}.xml").is_file()
        scene_xml = resolved / "scene.xml"
        assert scene_xml.is_file()
        model = mujoco.MjModel.from_xml_path(str(scene_xml))
        assert model.ngeom > 0

    for cam in CAM_NAMES:
        if _is_wheel_excluded_and_missing(cam):
            continue
        composed = load_model(f"camera_stand_with_{cam}")
        assert composed.ngeom > 0

    assert not (REPO_ROOT / "assets" / "cameras").exists()
    assert not (REPO_ROOT / "assets" / "gripper_g2").exists()
    for task in TASKS:
        assets_dir = REPO_ROOT / "examples" / task / "assets"
        for stale in ("xarm6", "gripper_g2", *UPSTREAM_PARTS):
            assert not (assets_dir / stale).exists() and not (assets_dir / stale).is_symlink()


@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize("cam_model", SUPPORTED_CAMERA_MODELS)
def test_all_examples_compile_with_every_camera_model(task: str, cam_model: str):
    if _is_wheel_excluded_and_missing(cam_model):
        pytest.skip(f"{cam_model!r} is excluded from the PyPI wheel")
    base_scene = REPO_ROOT / "examples" / task / "scene.xml"
    scene_path = resolve_task_scene(base_scene, camera_type="realsense", camera_model=cam_model)
    assert scene_path.is_file()
    assert scene_path.name == f"scene_{cam_model}.xml"
    assert resolve_task_scene(scene_path, camera_type="realsense", camera_model=cam_model) == (
        scene_path.resolve()
    )

    model = mujoco.MjModel.from_xml_path(str(scene_path))
    data = mujoco.MjData(model)
    _reset_initial_pose(model, data)

    link6_id = model.body("link6").id
    site_id = model.site("attachment_site").id
    r_l6 = data.xmat[link6_id].reshape(3, 3)
    tcp_in_l6 = r_l6.T @ (data.site_xpos[site_id] - data.xpos[link6_id])

    stand_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "camera_stand")
    if cam_model == "none":
        assert stand_id == -1
        assert tcp_in_l6 == pytest.approx([0.0, 0.0, 0.1735], abs=1e-6)
    else:
        assert stand_id >= 0
        assert model.body_weldid[stand_id] == model.body_weldid[link6_id]
        assert model.body_mass[stand_id] == pytest.approx(EXPECTED_STAND_MASS_KG, abs=1e-4)
        assert tcp_in_l6 == pytest.approx([0.0, 0.0, 0.1765], abs=1e-6)

    for key, body_name in CAM_BODY_NAME.items():
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        if key == cam_model:
            assert body_id >= 0
            assert model.body_weldid[body_id] == model.body_weldid[link6_id]
            assert model.body_mass[body_id] == pytest.approx(EXPECTED_CAM_MASS_KG[key], abs=1e-4)
        else:
            assert body_id == -1

    attached_bodies = {stand_id} | {
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        for name in CAM_BODY_NAME.values()
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name) >= 0
    }
    attached_bodies.discard(-1)
    for g_id in range(model.ngeom):
        if int(model.geom_bodyid[g_id]) in attached_bodies:
            group = int(model.geom_group[g_id])
            assert group in (2, 3)
            if group == 2:
                assert int(model.geom_contype[g_id]) == 0
                assert int(model.geom_conaffinity[g_id]) == 0
            else:
                assert int(model.geom_contype[g_id]) != 0 or int(model.geom_conaffinity[g_id]) != 0

    # Verify zero unintended contacts at the task's collision-free initial pose.
    if task == "obstacle_avoidance":
        checker = oa_planning.SceneChecker(scene_path)
        q_start = oa_planning.endpoint_candidates(
            checker, oa_planning.START_POSE, seed=0, name="start"
        )[0]
        data.qpos[:6] = q_start
        mujoco.mj_forward(model, data)

    for c in data.contact[: data.ncon]:
        b1 = int(model.geom_bodyid[c.geom1])
        b2 = int(model.geom_bodyid[c.geom2])
        pair = {model.body(b1).name, model.body(b2).name}
        assert b1 not in attached_bodies and b2 not in attached_bodies, (
            f"Unexpected contact with camera/bracket in {task}/{cam_model}: {pair}"
        )
        if pair not in ({"world", "link_base"}, {"world", "link1"}):
            assert float(c.dist) >= -2e-4, f"Unexpected penetration in {task}: {pair}"


def test_obstacle_avoidance_scene_checker_monitors_intra_gripper_clearance():
    checker = oa_planning.SceneChecker(oa_planning.SCENE)
    assert checker._intra_gripper_bodies == frozenset()
    q_start = oa_planning.endpoint_candidates(
        checker, oa_planning.START_POSE, seed=0, name="start"
    )[0]
    checker.min_distance(q_start)
    assert np.isfinite(checker.last_gripper_distance)


def test_camera_model_resolution_precedence_and_validation(tmp_path):
    assert resolve_camera_model("realsense", "auto") == "d435"
    assert resolve_camera_model("realsense", "d435i") == "d435"
    assert resolve_camera_model("orbbec", "auto") == "gemini_305"
    assert resolve_camera_model("orbbec", "gemini305") == "gemini_305"
    assert resolve_camera_model("orbbec", "d405") == "d405"
    assert resolve_camera_model("realsense", "zed_x_nano") == "zed_x_nano"
    assert resolve_camera_model("realsense", "camera_stand") == "camera_stand"
    assert resolve_camera_model("realsense", "none") == "none"

    with pytest.raises(ValueError, match="Unsupported camera model"):
        resolve_camera_model("realsense", "unknown_cam")

    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        yaml.safe_dump({"camera": {"type": "orbbec", "model": "auto"}}), encoding="utf-8"
    )
    parser = build_parser(None, default_config=cfg_path)
    opts = resolve_run_options(parser.parse_args([]))
    assert opts.camera_type == "orbbec" and opts.camera_model == "gemini_305"

    opts = resolve_run_options(parser.parse_args(["--camera-model", "zed_x_nano"]))
    assert opts.camera_model == "zed_x_nano"

    cfg_path.write_text(
        yaml.safe_dump({"camera": {"type": "orbbec", "model": "d405"}}), encoding="utf-8"
    )
    opts = resolve_run_options(parser.parse_args([]))
    assert opts.camera_model == "d405"
    opts = resolve_run_options(parser.parse_args(["--camera-model", "auto"]))
    assert opts.camera_model == "gemini_305"

    # obstacle_avoidance config/CLI precedence
    oa_cfg = tmp_path / "oa.yaml"
    oa_cfg.write_text(
        yaml.safe_dump({"mode": "sim", "headless": True, "camera": {"type": "orbbec"}}),
        encoding="utf-8",
    )
    oa_parser = oa_demo.build_parser()
    oa_opts, _, _ = oa_demo._load_options(
        oa_parser.parse_args(["--config", str(oa_cfg)]),
        {},
    )
    assert resolve_camera_model(oa_opts.camera_type, oa_opts.camera_model) == "gemini_305"
    oa_opts, _, _ = oa_demo._load_options(
        oa_parser.parse_args(["--config", str(oa_cfg), "--camera-model", "camera_stand"]),
        {},
    )
    assert resolve_camera_model(oa_opts.camera_type, oa_opts.camera_model) == "camera_stand"

    bad_oa = tmp_path / "bad_oa.yaml"
    bad_oa.write_text(yaml.safe_dump({"camera": {"extra": 1}}), encoding="utf-8")
    with pytest.raises(ValueError, match="unknown camera configuration keys"):
        oa_demo._load_options(oa_parser.parse_args(["--config", str(bad_oa)]), {})


@pytest.mark.parametrize("task", ["pick_cup", "stack_cups", "screw_nut"])
def test_task_sim_cli_uses_configured_camera_scene(task: str, tmp_path, monkeypatch):
    demo = importlib.import_module(f"examples.{task}.{task}")
    robot_cls_name = {
        "pick_cup": "CupRobot",
        "stack_cups": "StackCupRobot",
        "screw_nut": "ScrewNutRobot",
    }[task]
    run_fn_name = f"run_{task}"
    seen: list[Path] = []
    orig_cls = getattr(demo, robot_cls_name)

    def capture_init(self, *, viewer: bool, calibration=None, scene=demo.SCENE):
        seen.append(Path(scene).resolve())
        orig_cls.__mro__[1].__init__(self, scene, viewer=False, calibration=calibration)

    monkeypatch.setattr(orig_cls, "__init__", capture_init)
    monkeypatch.setattr(demo, run_fn_name, lambda *_a, **_kw: {"ok": True})

    cfg = tmp_path / "cfg.yaml"
    if _is_wheel_excluded_and_missing("gemini_305"):
        cfg.write_text(
            yaml.safe_dump(
                {"mode": "sim", "headless": True, "camera": {"type": "orbbec", "model": "d405"}}
            ),
            encoding="utf-8",
        )
        expected_scene = "scene_d405.xml"
    else:
        cfg.write_text(
            yaml.safe_dump({"mode": "sim", "headless": True, "camera": {"type": "orbbec"}}),
            encoding="utf-8",
        )
        expected_scene = "scene_gemini_305.xml"
    report_path = tmp_path / "sim.json"
    assert demo.main(["--config", str(cfg), "--report", str(report_path)]) == 0
    assert seen[-1].name == expected_scene


def test_apply_handeye_mount_syncs_yaw180_camera_stand():
    scene_path = resolve_task_scene(
        REPO_ROOT / "examples" / "pick_cup" / "scene.xml",
        camera_type="realsense",
        camera_model="d435",
    )
    model = mujoco.MjModel.from_xml_path(str(scene_path))
    data = mujoco.MjData(model)
    _reset_initial_pose(model, data)

    yaw180 = load_handeye_calibration(
        DEFAULT_HANDEYE_YAML.with_name("eye_in_hand.d435.yaw180.example.yaml")
    )
    apply_handeye_mount_to_model(model, data, yaw180)
    r_l6 = data.xmat[model.body("link6").id].reshape(3, 3)
    d435_in_l6 = r_l6.T @ (
        data.xpos[model.body("d435_body").id] - data.xpos[model.body("link6").id]
    )
    assert d435_in_l6[0] < -0.060

    std = load_handeye_calibration(DEFAULT_HANDEYE_YAML)
    apply_handeye_mount_to_model(model, data, std)
    r_l6 = data.xmat[model.body("link6").id].reshape(3, 3)
    d435_in_l6 = r_l6.T @ (
        data.xpos[model.body("d435_body").id] - data.xpos[model.body("link6").id]
    )
    assert d435_in_l6[0] > 0.060


def test_offscreen_wrist_render_distinguishes_all_camera_models():
    base_scene = REPO_ROOT / "examples" / "pick_cup" / "scene.xml"
    vis_dir = BUILD_DIR / "camera_vis_check"
    vis_dir.mkdir(parents=True, exist_ok=True)
    renders: dict[str, np.ndarray] = {}

    models_to_render = [m for m in SUPPORTED_CAMERA_MODELS if not _is_wheel_excluded_and_missing(m)]
    for cam_model in models_to_render:
        scene_path = resolve_task_scene(base_scene, camera_type="realsense", camera_model=cam_model)
        model = mujoco.MjModel.from_xml_path(str(scene_path))
        data = mujoco.MjData(model)
        mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
        mujoco.mj_forward(model, data)

        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = data.xpos[model.body("link6").id] + np.array([0.05, 0.0, -0.025])
        cam.distance = 0.20
        cam.azimuth = -135.0
        cam.elevation = -22.0

        try:
            with mujoco.Renderer(model, height=480, width=640) as renderer:
                renderer.update_scene(data, camera=cam)
                rgb = renderer.render().copy()
        except Exception as exc:  # noqa: BLE001 - CI runners without libEGL cannot open GL context
            if os.environ.get("CI") == "true":
                pytest.skip(f"OpenGL context unavailable in CI: {exc}")
            raise

        assert rgb.shape == (480, 640, 3)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        assert cv2.imwrite(str(vis_dir / f"wrist_{cam_model}.png"), bgr)
        renders[cam_model] = rgb.astype(np.float32)

    for i, a in enumerate(models_to_render):
        for b in models_to_render[i + 1 :]:
            diff = np.abs(renders[a] - renders[b])
            changed_px = int(np.count_nonzero(np.max(diff, axis=2) > 8.0))
            assert changed_px > 500, (
                f"Renders for {a} and {b} look indistinguishable ({changed_px} changed px)"
            )
