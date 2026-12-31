# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, UFACTORY Inc.
"""Offline regression tests for upstream ufactory_mujoco 0.3.0+ compatibility and option 1B."""

from __future__ import annotations

import importlib
import importlib.util
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace as NS

import mujoco
import numpy as np
import pytest
import yaml
from _helpers import (
    SYNTHETIC_XARM6_SN,
    load_synthetic_calibration,
    synthetic_calibration_path,
    write_synthetic_calibration_yaml,
)
from ufactory_mujoco.calibration import (
    CalibrationError,
    apply_calibration_to_model,
    flange_m_quat_to_tcp_mm_rpy,
    load_kinematics_calibration,
)
from ufactory_mujoco.compose import load_model
from ufactory_mujoco.kinematics import fk_pose
from ufactory_mujoco.safety import SafetyError

from common import paths
from common.camera_models import resolve_task_scene
from common.cli import build_parser, resolve_run_options
from common.paths import DEFAULT_HANDEYE_YAML, REPO_ROOT
from common.sim import TaskSimRobot
from common.sim2real import (
    flange_pose,
    open_calibrated_xarm,
    verify_controller_tcp_offset_and_fk,
)

TASKS = ("pick_cup", "stack_cups", "screw_nut", "obstacle_avoidance")


class _FakeAutoSyncArm:
    """Minimal read-only xArm controller fake backed by a calibrated xArm 6 MuJoCo model."""

    def __init__(self, model: mujoco.MjModel, *, sn: str = SYNTHETIC_XARM6_SN) -> None:
        self._model = model
        self._data = mujoco.MjData(model)
        self.connected = False
        self.axis = 6
        self.device_type = 6
        self.error_code = 0
        self.warn_code = 0
        self.state = 2
        self.is_simulation_robot = False
        self.tcp_offset = [0.0, 0.0, 172.0, 0.0, 0.0, 0.0]
        self.world_offset = [0.0] * 6
        self.tcp_load = [0.82, [0.0, 0.0, 48.0]]
        self.sn = sn
        self.q = np.array([0.0, -0.5, -0.4, 0.0, 0.9, 0.0], dtype=np.float64)
        self.events: list[str] = []

    def connect(self) -> None:
        self.connected = True
        self.events.append("connect")

    def disconnect(self) -> None:
        self.connected = False
        self.events.append("disconnect")

    def get_err_warn_code(self) -> tuple[int, tuple[int, int]]:
        return 0, (self.error_code, self.warn_code)

    def get_state(self) -> tuple[int, int]:
        return 0, self.state

    def get_robot_sn(self) -> tuple[int, str]:
        return 0, self.sn

    def get_servo_angle(
        self, is_radian: bool = True, is_real: bool = False
    ) -> tuple[int, list[float]]:
        del is_radian, is_real
        return 0, [*self.q.tolist(), 0.0]

    def get_forward_kinematics(
        self, angles, input_is_radian: bool = True, return_is_radian: bool = True
    ) -> tuple[int, list[float]]:
        del input_is_radian, return_is_radian
        q = np.asarray(angles[:6], dtype=np.float64)
        pos_m, quat = fk_pose(self._model, self._data, "attachment_site", q)
        pose = flange_m_quat_to_tcp_mm_rpy(
            pos_m, quat, self.tcp_offset, world_offset_mm_rad=self.world_offset
        )
        return 0, pose.tolist()


@pytest.mark.parametrize("task", TASKS)
def test_task_scenes_accept_xarm6_calibration_and_reject_mismatched_arm(task: str) -> None:
    scene_path = resolve_task_scene(REPO_ROOT / "examples" / task / "scene.xml")
    xarm6_calib = load_synthetic_calibration("xarm6")
    lite6_calib = load_synthetic_calibration("lite6")

    model = mujoco.MjModel.from_xml_path(str(scene_path))
    apply_calibration_to_model(model, xarm6_calib)

    with pytest.raises(CalibrationError):
        apply_calibration_to_model(model, lite6_calib)


@pytest.mark.parametrize("pass_as_path", [False, True])
def test_task_sim_robot_forwards_calibration_to_sim_robot(pass_as_path: bool) -> None:
    scene_path = resolve_task_scene(REPO_ROOT / "examples" / "pick_cup" / "scene.xml")
    calib_obj = load_synthetic_calibration("xarm6", perturb=True)
    calib_arg = synthetic_calibration_path("xarm6", perturb=True) if pass_as_path else calib_obj
    q = np.array([0.0, -0.55, -0.45, 0.0, 1.0, 0.0], dtype=np.float64)

    with TaskSimRobot(scene_path, viewer=False) as nominal:
        nominal.set_arm_qpos(q)
        mujoco.mj_forward(nominal.model, nominal.data)
        mujoco.mj_forward(nominal.model, nominal.eval_data)
        nom_pos = flange_pose(nominal.model, nominal.data)[:3, 3]
        nom_eval_pos = flange_pose(nominal.model, nominal.eval_data)[:3, 3]

    with TaskSimRobot(scene_path, viewer=False, calibration=calib_arg) as calibrated:
        calibrated.set_arm_qpos(q)
        mujoco.mj_forward(calibrated.model, calibrated.data)
        mujoco.mj_forward(calibrated.model, calibrated.eval_data)
        cal_pos = flange_pose(calibrated.model, calibrated.data)[:3, 3]
        cal_eval_pos = flange_pose(calibrated.model, calibrated.eval_data)[:3, 3]

    assert np.allclose(nom_pos, nom_eval_pos, atol=1e-12)
    assert np.allclose(cal_pos, cal_eval_pos, atol=1e-12)
    assert np.linalg.norm(cal_pos - nom_pos) > 5e-4


def test_verify_controller_tcp_offset_and_fk_handles_world_offset_and_fail_closed() -> None:
    calib = load_synthetic_calibration("xarm6")
    scene_path = resolve_task_scene(REPO_ROOT / "examples" / "pick_cup" / "scene.xml")
    model = load_model(scene_path, calibration=calib)
    data = mujoco.MjData(model)
    q = np.array([0.0, -0.55, -0.45, 0.0, 1.0, 0.0], dtype=np.float64)
    data.qpos[:6] = q
    mujoco.mj_forward(model, data)

    t_mj = flange_pose(model, data)
    mj_quat = np.empty(4, dtype=np.float64)
    mujoco.mju_mat2Quat(mj_quat, t_mj[:3, :3].reshape(9))
    tcp_offset = [0.0, 0.0, 172.0, 0.0, 0.0, 0.0]
    world_offset = [25.0, -15.0, 10.0, 0.01, -0.02, 0.15]
    sdk_tcp = flange_m_quat_to_tcp_mm_rpy(
        t_mj[:3, 3], mj_quat, tcp_offset, world_offset_mm_rad=world_offset
    )

    arm_ok = NS(
        tcp_offset=tcp_offset,
        world_offset=world_offset,
        tcp_load=[0.82, [0.0, 0.0, 48.0]],
        error_code=0,
        get_forward_kinematics=lambda angles, **kw: (0, sdk_tcp.tolist()),
    )
    robot_ok = NS(_arm=arm_ok, model=model, data=data, get_joint_positions=lambda: q.copy())
    checked = verify_controller_tcp_offset_and_fk(robot_ok, settle_timeout_s=0.0)
    assert checked["ok"] is True
    assert checked["world_offset_mm_rad"] == world_offset
    assert checked["fk_flange_pos_error_mm"] < 1e-6

    # Mismatched world_offset must fail FK agreement check.
    arm_bad_wo = NS(**{**arm_ok.__dict__, "world_offset": [0.0] * 6})
    robot_bad_wo = NS(_arm=arm_bad_wo, model=model, data=data, get_joint_positions=lambda: q.copy())
    with pytest.raises(SafetyError, match="disagrees with calibrated MuJoCo link6"):
        verify_controller_tcp_offset_and_fk(robot_bad_wo, settle_timeout_s=0.0)

    # Servo errors 10-17 suppress world_offset updates in xarm-python-sdk -> fail closed.
    arm_err = NS(**{**arm_ok.__dict__, "error_code": 12})
    robot_err = NS(_arm=arm_err, model=model, data=data, get_joint_positions=lambda: q.copy())
    with pytest.raises(SafetyError, match="world_offset"):
        verify_controller_tcp_offset_and_fk(robot_err, settle_timeout_s=0.0)


def test_open_calibrated_xarm_option_1b_auto_sync_and_explicit(tmp_path: Path) -> None:
    calib_ref = load_synthetic_calibration("xarm6", perturb=True)
    ref_model = load_model("xarm6", scene=False, calibration=calib_ref)
    scene_path = resolve_task_scene(REPO_ROOT / "examples" / "pick_cup" / "scene.xml")
    created_arms: list[_FakeAutoSyncArm] = []
    close_order: list[str] = []

    class TrackingRobot:
        def __init__(self, ip, *, robot, gripper, model_path, calibration, read_only, arm_api=None):
            assert arm_api is not None
            self.ip = ip
            self.robot = robot
            self.gripper = gripper
            self.model_path = model_path
            self.calibration = calibration
            self.read_only = read_only
            self._arm = arm_api

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_val, exc_tb):
            close_order.append("robot_close")
            assert self._arm.connected is True

    def factory(_ip: str) -> _FakeAutoSyncArm:
        arm = _FakeAutoSyncArm(ref_model, sn=SYNTHETIC_XARM6_SN)
        orig_disconnect = arm.disconnect

        def tracked_disconnect() -> None:
            close_order.append("arm_disconnect")
            orig_disconnect()

        arm.disconnect = tracked_disconnect  # type: ignore[method-assign]
        created_arms.append(arm)
        return arm

    # First run auto-creates <calibrations_dir>/xarm6_kinematics_<full SN>.yaml on one connection.
    with open_calibrated_xarm(
        "127.0.0.1",
        model_path=scene_path,
        calibration_path=None,
        calibrations_dir=tmp_path,
        robot_cls=TrackingRobot,
        arm_factory=factory,
    ) as (robot, calib, status):
        assert status == "created"
        assert calib.serial_number == SYNTHETIC_XARM6_SN
        assert (
            calib.source_path
            == (tmp_path / f"xarm6_kinematics_{SYNTHETIC_XARM6_SN}.yaml").resolve()
        )
        assert calib.source_path.is_file()
        assert robot.calibration is calib
        assert len(created_arms) == 1
        assert created_arms[0].connected is True
    assert close_order == ["robot_close", "arm_disconnect"]

    # Second run against identical controller FK reuses the synced file without rewriting.
    with open_calibrated_xarm(
        "127.0.0.1",
        model_path=scene_path,
        calibration_path=None,
        calibrations_dir=tmp_path,
        robot_cls=TrackingRobot,
        arm_factory=factory,
    ) as (_robot, calib2, status2):
        assert status2 == "unchanged"
        assert calib2.sha256 == calib.sha256

    # Explicit calibration skips sync_controller_calibration and returns status="explicit".
    explicit_path = tmp_path / f"xarm6_kinematics_{SYNTHETIC_XARM6_SN}.yaml"
    seen_arm_api: list[object] = []

    class ExplicitRobot:
        def __init__(self, *args, calibration, arm_api=None, **kwargs):
            del args, kwargs
            self.calibration = calibration
            seen_arm_api.append(arm_api)

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_val, exc_tb):
            return None

    with open_calibrated_xarm(
        "127.0.0.1",
        model_path=scene_path,
        calibration_path=explicit_path,
        calibrations_dir=tmp_path,
        robot_cls=ExplicitRobot,
        arm_factory=lambda _ip: (_ for _ in ()).throw(AssertionError("should not auto-sync")),
    ) as (robot, calib3, status3):
        assert status3 == "explicit"
        assert calib3.source_path == explicit_path.resolve()
        assert robot.calibration is calib3
        assert seen_arm_api == [None]


def test_sn_batch_admission_rejects_legacy_xarm6_sn(tmp_path: Path) -> None:
    legacy_path = write_synthetic_calibration_yaml(
        tmp_path, "xarm6", serial_number="XI130405TEST06"
    )
    with pytest.raises(CalibrationError, match="1305"):
        load_kinematics_calibration(legacy_path, robot="xarm6")

    valid_path = write_synthetic_calibration_yaml(
        tmp_path, "xarm6", serial_number=SYNTHETIC_XARM6_SN
    )
    calib = load_kinematics_calibration(valid_path, robot="xarm6")
    assert calib.serial_number == SYNTHETIC_XARM6_SN


@pytest.mark.parametrize("task_name", ["pick_cup", "stack_cups", "screw_nut"])
def test_sim2real_pipelines_record_calibration_and_bind_connection(
    task_name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pipeline = importlib.import_module(f"examples.{task_name}.sim2real")
    calib = load_synthetic_calibration("xarm6")
    fake_arm = NS(
        connected=True, tcp_offset=[0.0, 0.0, 172.0, 0.0, 0.0, 0.0], tcp_load=[0.82, [0, 0, 48]]
    )
    fake_robot = NS(
        _arm=fake_arm,
        model=None,
        data=None,
        serial_number=calib.serial_number,
        calibration=calib,
        motion_unlocked=False,
        get_joint_positions=lambda: np.zeros(6, dtype=np.float64),
        unlock_motion=lambda _vm: None,
        set_gripper_gap=lambda *_a, **_kw: None,
    )

    @contextmanager
    def fake_open(*args, **kwargs):
        del args, kwargs
        yield fake_robot, calib, "created"

    monkeypatch.setattr(pipeline, "open_calibrated_xarm", fake_open)
    monkeypatch.setattr(
        pipeline,
        "verify_controller_tcp_offset_and_fk",
        lambda _r: {
            "ok": True,
            "tcp_offset_mm_rad": [0.0, 0.0, 172.0, 0.0, 0.0, 0.0],
            "world_offset_mm_rad": [0.0] * 6,
            "fk_flange_pos_error_mm": 0.001,
            "fk_flange_rot_error_deg": 0.0001,
        },
    )
    monkeypatch.setattr(pipeline, "flange_pose", lambda *_a: np.eye(4, dtype=np.float64))

    fake_twin = NS(
        ok=True,
        metrics={
            "error_mm": 1.0,
            "tilt_deg": 0.5,
            "coaxial_error_mm": 0.2,
            "nested_steps_mm": [9.5],
            "stroke_count": 1,
            "rotated_deg": 360.0,
            "nut_z_mm": 14.0,
            "xy_error_mm": 0.1,
            "expected_nut_z_mm": 14.0,
        },
        min_camera_z_mm=150.0,
        min_collision_dist_mm=20.0,
        planned_trajectory_rad=np.zeros((2, 6), dtype=np.float64),
        phases=NS(
            approach_waypoints=[np.zeros(6)],
            lift_flip_place_waypoints=[np.zeros(6)],
            retreat_waypoints=[np.zeros(6)],
        ),
        cycles=[],
        waypoints=NS(
            approach_waypoints=[np.zeros(6)],
            lift_align_waypoints=[np.zeros(6)],
            stroke_waypoints=[[np.zeros(6)]],
            rewind_waypoints=[],
            retreat_waypoints=[np.zeros(6)],
        ),
        as_dict=lambda: {"ok": True},
    )
    monkeypatch.setattr(pipeline, "run_digital_twin_check", lambda *_a, **_kw: fake_twin)

    common_kwargs = {
        "handeye_path": DEFAULT_HANDEYE_YAML,
        "headless": True,
        "post_verify": False,
        "report_path": tmp_path / f"{task_name}_dry.json",
    }
    if task_name == "pick_cup":
        common_kwargs["cup_pose_override"] = (0.46, -0.07, 140.0)
    elif task_name == "stack_cups":
        common_kwargs["cup_poses_override"] = [0.50, -0.12, 0.0, 0.48, 0.08, 20.0]
    else:
        common_kwargs["nut_pose_override"] = (0.3538, -0.0114, 0.0)
        common_kwargs["screw_xy_override"] = (0.3560, -0.1028)

    dry_report = pipeline.run_sim2real_pipeline(mode="dry-run", **common_kwargs)
    assert dry_report["calibration_path"] == str(calib.source_path)
    assert dry_report["calibration_sync_status"] == "created"
    assert dry_report["calibration_sha256"] == calib.sha256

    seen_bound: list[object] = []

    def stop_at_verify(*_a, **kwargs):
        seen_bound.append(kwargs.get("bound_connection"))
        raise SafetyError("stop after binding check")

    monkeypatch.setattr(pipeline, "verify_real_motion", stop_at_verify)
    if task_name == "screw_nut":
        monkeypatch.setattr(pipeline, "DEFAULT_EXEC_LOG_PATH", tmp_path / "exec.log")
    with pytest.raises(SafetyError, match="stop after binding check"):
        pipeline.run_sim2real_pipeline(
            mode="real",
            confirm_real=True,
            **{**common_kwargs, "report_path": tmp_path / f"{task_name}_real.json"},
        )
    assert seen_bound == [fake_robot]


def test_cli_calibration_null_and_explicit_resolution(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump({"robot": {"calibration": None}}), encoding="utf-8")
    parser = build_parser(None, default_config=cfg_path)
    assert resolve_run_options(parser.parse_args([])).calibration_path is None

    cfg_path.write_text(yaml.safe_dump({"robot": {"calibration": ""}}), encoding="utf-8")
    assert resolve_run_options(parser.parse_args([])).calibration_path is None

    explicit = tmp_path / "my_calib.yaml"
    assert resolve_run_options(
        parser.parse_args(["--calibration", str(explicit)])
    ).calibration_path == str(explicit)


def test_ensure_ufactory_mujoco_env_and_installed_package_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    custom_root = tmp_path / "custom_upstream"
    custom_root.mkdir()
    orig_sys_path = list(sys.path)
    try:
        sys.path[:] = [p for p in sys.path if p != str(custom_root)]
        monkeypatch.setenv("UFACTORY_MUJOCO_ROOT", str(custom_root))
        paths.ensure_ufactory_mujoco()
        assert sys.path[0] == str(custom_root.resolve())

        # Without env override, an already-importable package takes precedence over sibling checkout.
        sibling = paths.WORKSPACE_ROOT / "ufactory_mujoco"
        monkeypatch.delenv("UFACTORY_MUJOCO_ROOT", raising=False)
        sys.path[:] = [p for p in sys.path if p != str(sibling)]
        monkeypatch.setattr(
            importlib.util,
            "find_spec",
            lambda name: object() if name == "ufactory_mujoco" else None,
        )
        paths.ensure_ufactory_mujoco()
        assert str(sibling) not in sys.path
    finally:
        sys.path[:] = orig_sys_path
