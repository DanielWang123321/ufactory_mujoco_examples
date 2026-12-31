# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, UFACTORY Inc.
"""Batched MuJoCo xArm6 + Gripper G2 tabletop pick-and-place environment (v5 contract).

Key design points:
- Flange reference is ``link6`` (via ``flange_site``), NOT ``attachment_site`` (fingertip TCP),
  matching ``ufactory_genesis`` Pick-Place v5 exactly (``HOME_EE_POS=(0.30, 0.0, 0.30)``).
- 50 Hz control (``ctrl_dt=0.02 s``) with 5 firmware-rate ticks (250 Hz, ``dt_tick=0.004 s``)
  and 2 physics substeps per tick (``opt.timestep=0.002 s``), 1:1 with Genesis.
- Native MuJoCo 4.2.0 ``mjSENS_CONTACT`` netforce sensors (``found, fx, fy, fz``) for
  left/right fingers-to-cube, table-to-cube, and table-to-``link1`` subtree (excludes ``link_base``).
- Supports ``noslip_mode`` (``"primal"`` default via ``mjENBL_PRIMALNOSLIP``, ``"dual"``, ``"off"``),
  opt-in ``servo_lag`` (arm actuators only, gripper unlagged), and opt-in C31 collision monitoring.
"""

from __future__ import annotations

import math
import os
from typing import Any, Literal

import mujoco
import numpy as np
import torch
from mujoco import rollout
from numpy.typing import NDArray
from ufactory_mujoco.collision_detection import (
    BatchedCollisionCheckResult,
    BatchedCurrentCollisionDetector,
)
from ufactory_mujoco.compose import compose_spec
from ufactory_mujoco.g2 import (
    G2_LINKAGE_GEOMETRY,
    G2Controller,
    G2Model,
    gripper_g2_gap_m_to_sim_drive,
)
from ufactory_mujoco.joint_dynamics import (
    DEFAULT_JOINT_DYNAMICS,
    JointDynamicsSelection,
    inject_joint_dynamics,
)
from ufactory_mujoco.servo_lag import (
    ServoLagConfig,
    ServoLagFilter,
    apply_mujoco_actuator_delay,
    extract_pd_tau_s,
    resolve_servo_lag_config,
    seed_mujoco_actuator_history,
)

from examples.rl.core.batched_ik import BatchArmIK, BatchArmKinematics
from examples.rl.core.batched_mujoco import BatchKinematicsChain, normalize_env_indices
from examples.rl.training.env_protocol import TERMINAL_OBS_ENV_IDS_KEY, TERMINAL_OBSERVATIONS_KEY
from examples.rl.training.pick_place_config import (
    ACTION_CLIP,
    ACTION_SCALE,
    CLOSE_FLOOR_GAP_M,
    CTRL_DT,
    CUBE_REST_Z,
    CUBE_SIZE,
    DRAG_LIMIT_M,
    EPISODE_LENGTH_S,
    G2_FORCE_PERCENT,
    G2_SPEED_PERCENT,
    GAP_ACTION_SCALE,
    GRIPPER_DOWN_QUAT_WXYZ,
    GRIPPER_G2_OPEN_GAP_M,
    HOME_EE_POS,
    HOME_Q_XARM6,
    MAX_NEAR_TABLE_DESCENT_M_S,
    NEAR_TABLE_M,
    OBJECT_MASS_KG,
    PICK_PLACE_ACTION_CONTRACT,
    PICK_PLACE_CONTROL,
    PICK_PLACE_ENV_VERSION,
    PICK_PLACE_NUM_ACTIONS,
    PICK_PLACE_NUM_OBS,
    PICK_PLACE_ROBOT,
    PLACE_CLEARANCE_M,
    PRE_GRASP_GAP_M,
    PRE_LIFT_PAD_FLOOR_Z,
    PRESS_LIMIT_M,
    RELEASE_MAX_HEIGHT_M,
    REWARD_GAMMA,
    SAFE_LIFT_Z,
    SETPOINT_LEASH_M,
    SIM_RATE_HZ,
    SPAWN_X,
    SPAWN_XY_LOWER,
    SPAWN_XY_UPPER,
    SPAWN_Y,
    SUBSTEPS,
    SUCCESS_HOLD_STEPS,
    TABLE_OVERLOAD_MARGIN_N,
    TABLE_POS,
    TABLE_SIZE,
    TARGET_PAD_POS,
    TARGET_PAD_SIZE,
    TARGET_TOL_M,
    TARGET_X,
    TARGET_Y,
    TILT_LIMIT_DEG,
    TOUCHDOWN_REF_MARGIN_Z,
    WORKSPACE_LOWER,
    WORKSPACE_UPPER,
)

from .metrics import SUPPORT_FORCE_N, PickPlaceMetrics, cube_clearance, grasp_distance

FloatArray = NDArray[np.float64]
NoslipMode = Literal["primal", "dual", "off"]
GravityMode = Literal["gravcomp", "subtick_ff"]

NOSLIP_MODES: tuple[NoslipMode, ...] = ("primal", "dual", "off")
_ARM_BODY_EXCLUDE = frozenset({"world", "table", "cube", "target_pad"})


def _contact_sensor_template() -> tuple[Any, list[int]]:
    probe_xml = (
        "<mujoco><worldbody>"
        "<body name='t'><geom name='tg' size='0.1'/></body>"
        "<body name='r'><body name='c'><geom name='cg' size='0.1'/></body></body>"
        "</worldbody>"
        "<sensor><contact name='s' body1='t' subtree2='r' data='found force' reduce='netforce' num='1'/></sensor>"
        "</mujoco>"
    )
    ps = mujoco.MjSpec.from_string(probe_xml)
    return ps.sensors[0].reftype, list(ps.sensors[0].intprm)


def _build_pick_place_spec(
    *,
    sim_dt: float,
    gravity_mode: GravityMode,
    noslip_mode: NoslipMode,
    object_mass_kg: float,
    servo_lag: ServoLagConfig | str | None,
) -> tuple[mujoco.MjSpec, list[str], ServoLagConfig | None]:
    spec = compose_spec(arm=PICK_PLACE_ROBOT, gripper="gripper_g2")
    spec.option.timestep = float(sim_dt)
    if noslip_mode == "primal":
        spec.option.noslip_iterations = 3
    elif noslip_mode == "dual":
        spec.option.noslip_iterations = 3
    else:
        spec.option.noslip_iterations = 0

    if gravity_mode == "gravcomp":
        for body in spec.bodies:
            if body.name not in _ARM_BODY_EXCLUDE:
                body.gravcomp = 1.0

    # Add flange_site on link6 and pad sites on left_finger / right_finger.
    g = G2_LINKAGE_GEOMETRY
    found_sites = set()
    for body in spec.bodies:
        if body.name == "link6":
            body.add_site(name="flange_site", pos=[0.0, 0.0, 0.0])
            found_sites.add("flange_site")
        elif body.name == "left_finger":
            body.add_site(name="left_pad_site", pos=[0.0, g.pad_inner_y_m, g.pad_center_z_m])
            found_sites.add("left_pad_site")
        elif body.name == "right_finger":
            body.add_site(name="right_pad_site", pos=[0.0, -g.pad_inner_y_m, g.pad_center_z_m])
            found_sites.add("right_pad_site")
    if found_sites != {"flange_site", "left_pad_site", "right_pad_site"}:
        raise RuntimeError(f"missing expected pick-place bodies; added sites={sorted(found_sites)}")

    # Disable collision on the bundled z=0 floor plane so only table_geom supports the cube
    # (mirrors ufactory_genesis gs.morphs.Plane(collision=False) and avoids splitting normal force 50/50).
    for geom in spec.geoms:
        if geom.name == "floor":
            geom.contype = 0
            geom.conaffinity = 0

    # Table (static), decorative target pad (no collision), and free 30 mm cube.
    tb = spec.worldbody.add_body(name="table", pos=list(TABLE_POS))
    tb.add_geom(
        name="table_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[s * 0.5 for s in TABLE_SIZE],
        friction=[1.0, 0.005, 0.0001],
        rgba=[0.22, 0.24, 0.27, 1.0],
    )
    tp = spec.worldbody.add_body(name="target_pad", pos=list(TARGET_PAD_POS))
    tp.add_geom(
        name="target_pad_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[s * 0.5 for s in TARGET_PAD_SIZE],
        contype=0,
        conaffinity=0,
        rgba=[0.15, 0.75, 0.35, 1.0],
    )
    cb = spec.worldbody.add_body(name="cube", pos=[SPAWN_X, SPAWN_Y, CUBE_REST_Z])
    cb.add_freejoint(name="cube_freejoint")
    cb.add_geom(
        name="cube_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[CUBE_SIZE * 0.5] * 3,
        mass=float(object_mass_kg),
        friction=[1.0, 1.0, 0.005],
        rgba=[0.90, 0.15, 0.08, 1.0],
    )

    # Native MuJoCo 4.2.0 contact netforce sensors.
    subtree_type, intprm = _contact_sensor_template()
    for sname, otype, oname, rtype, rname in (
        ("c_left_cube", mujoco.mjtObj.mjOBJ_BODY, "left_finger", mujoco.mjtObj.mjOBJ_BODY, "cube"),
        (
            "c_right_cube",
            mujoco.mjtObj.mjOBJ_BODY,
            "right_finger",
            mujoco.mjtObj.mjOBJ_BODY,
            "cube",
        ),
        ("c_table_cube", mujoco.mjtObj.mjOBJ_BODY, "table", mujoco.mjtObj.mjOBJ_BODY, "cube"),
        ("c_table_robot", mujoco.mjtObj.mjOBJ_BODY, "table", subtree_type, "link1"),
    ):
        s = spec.add_sensor(
            name=sname,
            type=mujoco.mjtSensor.mjSENS_CONTACT,
            objtype=otype,
            objname=oname,
            reftype=rtype,
            refname=rname,
        )
        s.intprm = intprm

    arm_act_names = [a.name for a in spec.actuators if a.name != "gripper"]
    if len(arm_act_names) != 6:
        raise RuntimeError(f"expected 6 arm actuators, got {arm_act_names}")

    lag_pre: ServoLagConfig | None = None
    if servo_lag is not None:
        lag_pre = resolve_servo_lag_config(servo_lag, robot_key=PICK_PLACE_ROBOT, dof=6)
        if lag_pre.mode == "mujoco_delay":
            # Apply native delay ONLY to arm actuators (act1..act6); leave gripper unlagged.
            apply_mujoco_actuator_delay(spec, arm_act_names, lag_pre, dt_s=sim_dt)

    return spec, arm_act_names, lag_pre


class MuJoCoPickPlaceEnv:
    """Contract-compatible batched MuJoCo xArm6 + Gripper G2 Pick-Place v5 environment."""

    def __init__(
        self,
        *,
        num_envs: int = 256,
        device: str | torch.device = "cpu",
        nthread: int | None = None,
        noslip_mode: NoslipMode = "primal",
        gravity_mode: GravityMode = "gravcomp",
        joint_dynamics: JointDynamicsSelection | None = DEFAULT_JOINT_DYNAMICS,
        servo_lag: ServoLagConfig | str | None = None,
        collision_sensitivity: int = 0,
        reward_cfg: dict[str, float] | None = None,
        ctrl_dt: float = CTRL_DT,
        sim_rate_hz: float = SIM_RATE_HZ,
        substeps: int = SUBSTEPS,
        episode_length_s: float = EPISODE_LENGTH_S,
        action_scale: float = ACTION_SCALE,
        action_clip: float = ACTION_CLIP,
        gap_action_scale: float = GAP_ACTION_SCALE,
        setpoint_leash_m: float = SETPOINT_LEASH_M,
        pre_grasp_gap_m: float = PRE_GRASP_GAP_M,
        close_floor_gap_m: float = CLOSE_FLOOR_GAP_M,
        reward_gamma: float = REWARD_GAMMA,
        place_clearance_m: float = PLACE_CLEARANCE_M,
        release_max_height_m: float = RELEASE_MAX_HEIGHT_M,
        press_limit_m: float = PRESS_LIMIT_M,
        near_table_m: float = NEAR_TABLE_M,
        max_near_table_descent_m_s: float = MAX_NEAR_TABLE_DESCENT_M_S,
        table_overload_margin_n: float = TABLE_OVERLOAD_MARGIN_N,
        place_success_dist_m: float = TARGET_TOL_M,
        drag_limit_m: float = DRAG_LIMIT_M,
        tilt_limit_deg: float = TILT_LIMIT_DEG,
        success_hold_steps: int = SUCCESS_HOLD_STEPS,
        object_mass_kg: float = OBJECT_MASS_KG,
        g2_speed_percent: float = G2_SPEED_PERCENT,
        g2_force_percent: float = G2_FORCE_PERCENT,
        obj_ang_frame: Literal["world", "local"] = "world",
        seed: int = 1,
    ) -> None:
        if num_envs < 1:
            raise ValueError(f"num_envs must be positive, got {num_envs}")
        if noslip_mode not in NOSLIP_MODES:
            raise ValueError(
                f"unsupported noslip_mode {noslip_mode!r}; expected one of {NOSLIP_MODES}"
            )
        if obj_ang_frame not in ("world", "local"):
            raise ValueError(
                f"unsupported obj_ang_frame {obj_ang_frame!r}; expected 'world' or 'local'"
            )
        if collision_sensitivity < 0 or collision_sensitivity > 5:
            raise ValueError(
                f"collision_sensitivity must be in [0, 5], got {collision_sensitivity}"
            )
        self.obj_ang_frame: Literal["world", "local"] = obj_ang_frame
        self.requested_gravity_mode: GravityMode = gravity_mode
        if collision_sensitivity > 0 and gravity_mode == "gravcomp":
            gravity_mode = "subtick_ff"

        self.num_envs = int(num_envs)
        self.num_obs = PICK_PLACE_NUM_OBS
        self.num_actions = PICK_PLACE_NUM_ACTIONS
        self.num_privileged_obs = None
        self.device = torch.device(device)
        self.noslip_mode: NoslipMode = noslip_mode
        self.gravity_mode: GravityMode = gravity_mode
        self.collision_sensitivity = int(collision_sensitivity)
        self.render_mode = None
        self.total_env_steps = 0

        self.ctrl_dt = float(ctrl_dt)
        self.sim_rate_hz = float(sim_rate_hz)
        self.tick_dt = 1.0 / self.sim_rate_hz
        self.n_phys_steps = max(1, int(round(self.ctrl_dt / self.tick_dt)))
        self.substeps = max(1, int(substeps))
        self.sim_dt = self.tick_dt / self.substeps
        self.max_episode_length = math.ceil(float(episode_length_s) / self.ctrl_dt)

        self.action_scale = float(action_scale)
        self.action_clip = float(action_clip)
        self.action_bounds = (-self.action_clip, self.action_clip)
        self.gap_action_scale = float(gap_action_scale)
        self.setpoint_leash_m = float(setpoint_leash_m)
        self.pre_grasp_gap_m = float(pre_grasp_gap_m)
        self.close_floor_gap_m = float(close_floor_gap_m)
        self.reward_gamma = float(reward_gamma)
        self.place_clearance_m = float(place_clearance_m)
        self.release_max_height_m = float(release_max_height_m)
        self.press_limit_m = float(press_limit_m)
        self.near_table_m = float(near_table_m)
        self.max_near_table_descent_m_s = float(max_near_table_descent_m_s)
        self.table_overload_margin_n = float(table_overload_margin_n)
        self.place_success_dist_m = float(place_success_dist_m)
        self.drag_limit_m = float(drag_limit_m)
        self.tilt_limit_deg = float(tilt_limit_deg)
        self.success_hold_steps = int(success_hold_steps)
        self.object_mass_kg = float(object_mass_kg)
        self.g2_speed_percent = float(g2_speed_percent)
        self.g2_force_percent = float(g2_force_percent)
        self.reward_scales = dict(reward_cfg or {})

        default_threads = min(max(1, (os.cpu_count() or 1) // 2), self.num_envs, 20)
        self.nthread = int(
            default_threads if nthread is None else max(1, min(int(nthread), self.num_envs))
        )

        spec, arm_act_names, lag_pre = _build_pick_place_spec(
            sim_dt=self.sim_dt,
            gravity_mode=self.gravity_mode,
            noslip_mode=self.noslip_mode,
            object_mass_kg=self.object_mass_kg,
            servo_lag=servo_lag,
        )
        self.model = spec.compile()
        primal_bit = getattr(mujoco.mjtEnableBit, "mjENBL_PRIMALNOSLIP", None)
        if self.noslip_mode == "primal":
            if primal_bit is None:
                raise RuntimeError(
                    f"noslip_mode='primal' requires MuJoCo >= 4.2.0 with mjENBL_PRIMALNOSLIP "
                    f"(found {mujoco.__version__})"
                )
            self.model.opt.enableflags |= int(primal_bit)
        elif primal_bit is not None:
            self.model.opt.enableflags &= ~int(primal_bit)
        if joint_dynamics is not None:
            inject_joint_dynamics(self.model, joint_dynamics, robot=PICK_PLACE_ROBOT)

        self.arm_act_ids = np.array(
            [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in arm_act_names],
            dtype=np.intp,
        )
        self.gripper_act_id = int(
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "gripper")
        )
        self.arm_qpos_ids = np.array(
            [
                int(self.model.jnt_qposadr[self.model.actuator_trnid[a, 0]])
                for a in self.arm_act_ids
            ],
            dtype=np.intp,
        )
        self.arm_dof_ids = np.array(
            [int(self.model.jnt_dofadr[self.model.actuator_trnid[a, 0]]) for a in self.arm_act_ids],
            dtype=np.intp,
        )
        self.gripper_jnt_ids = np.array(
            [
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
                for name in (
                    "left_driver_joint",
                    "left_finger_joint",
                    "left_inner_knuckle_joint",
                    "right_driver_joint",
                    "right_finger_joint",
                    "right_inner_knuckle_joint",
                )
            ],
            dtype=np.intp,
        )
        self.gripper_qpos_ids = np.array(
            [int(self.model.jnt_qposadr[j]) for j in self.gripper_jnt_ids], dtype=np.intp
        )
        self.gripper_driver_qadr = int(self.gripper_qpos_ids[0])
        self.gripper_driver_vadr = int(self.model.jnt_dofadr[self.gripper_jnt_ids[0]])
        cube_jnt = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "cube_freejoint"))
        self.cube_qpos_adr = int(self.model.jnt_qposadr[cube_jnt])
        self.cube_qvel_adr = int(self.model.jnt_dofadr[cube_jnt])

        # Sensor addresses (each netforce contact sensor has dim=4: [found, fx, fy, fz]).
        def _s_adr(name: str) -> int:
            return int(
                self.model.sensor_adr[
                    mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, name)
                ]
            )

        self._s_left = _s_adr("c_left_cube")
        self._s_right = _s_adr("c_right_cube")
        self._s_table_cube = _s_adr("c_table_cube")
        self._s_table_robot = _s_adr("c_table_robot")

        # Batched G2 servo controller (constant speed/force => constant actuator torque limit).
        self.g2_model = G2Model.load()
        self.g2_controller = G2Controller(
            self.g2_model,
            num_envs=self.num_envs,
            initial_position_mm=self.pre_grasp_gap_m * 1000.0,
        )
        self.g2_controller.command(
            self.pre_grasp_gap_m * 1000.0, self.g2_speed_percent, self.g2_force_percent
        )
        g2_limit = float(self.g2_controller.torque_limit_nm[0])
        self.model.actuator_forcerange[self.gripper_act_id] = (-g2_limit, g2_limit)
        self._g2_vel_bias_gain = float(self.g2_controller.kv / self.g2_controller.kp)

        # Servo lag (arm only, default off).
        self.pd_tau_s = extract_pd_tau_s(self.model, self.arm_act_ids.tolist())
        if lag_pre is not None and lag_pre.enabled:
            self.servo_lag_config = resolve_servo_lag_config(
                lag_pre, robot_key=PICK_PLACE_ROBOT, dof=6, pd_tau_s=self.pd_tau_s
            )
            self.servo_lag_filter: ServoLagFilter | None = ServoLagFilter(
                self.servo_lag_config, dof=6, num_envs=self.num_envs, dt_s=self.tick_dt
            )
        else:
            self.servo_lag_config = ServoLagConfig(mode="off")
            self.servo_lag_filter = None

        # Exact vectorized FK & IK on link6 flange + finger pad centers.
        self.flange_kin = BatchArmKinematics(self.model, site_name="flange_site")
        self.arm_ik = BatchArmIK(self.flange_kin)
        self.left_pad_fk = BatchKinematicsChain(self.model, site_name="left_pad_site")
        self.right_pad_fk = BatchKinematicsChain(self.model, site_name="right_pad_site")
        self.ee_quat_wxyz_np = np.asarray(GRIPPER_DOWN_QUAT_WXYZ, dtype=np.float64)
        self.home_q_np = np.asarray(HOME_Q_XARM6, dtype=np.float64)

        # State layout for Rollout (FULLPHYSICS includes mjSTATE_HISTORY).
        self._state_spec = int(mujoco.mjtState.mjSTATE_FULLPHYSICS)
        self._nstate = int(mujoco.mj_stateSize(self.model, self._state_spec))
        self._nq = int(self.model.nq)
        self._nv = int(self.model.nv)
        self._q_off = 1
        self._v_off = 1 + self._nq
        self._state = np.zeros((self.num_envs, self._nstate), dtype=np.float64)
        self._sensordata = np.zeros((self.num_envs, self.model.nsensordata), dtype=np.float64)
        self._has_history = int(getattr(self.model, "nhistory", 0)) > 0
        self._tmp_data = mujoco.MjData(self.model)

        self._pool: rollout.Rollout | None = None
        self._datas: list[mujoco.MjData] = []
        self._inv_model: mujoco.MjModel | None = None
        self._inv_data: mujoco.MjData | None = None
        self._collision_detector: BatchedCurrentCollisionDetector | None = None
        self._last_collision_result: BatchedCollisionCheckResult | None = None
        self._collision_trigger_count = np.zeros(self.num_envs, dtype=np.int64)
        self._collision_active_steps = np.zeros(self.num_envs, dtype=np.int64)
        self._collision_active_duration_s = np.zeros(self.num_envs, dtype=np.float64)
        self._collision_prev_triggered = np.zeros(self.num_envs, dtype=bool)

        if self.gravity_mode == "gravcomp":
            self._pool = rollout.Rollout(nthread=self.nthread)
            self._datas = [mujoco.MjData(self.model) for _ in range(self.nthread)]
            self._ctrl_tick = np.empty(
                (self.num_envs, self.substeps, self.model.nu), dtype=np.float64
            )
            self._state_tick = np.empty(
                (self.num_envs, self.substeps, self._nstate), dtype=np.float64
            )
            self._sensor_tick = np.empty(
                (self.num_envs, self.substeps, self.model.nsensordata), dtype=np.float64
            )
        else:
            self._datas = [mujoco.MjData(self.model) for _ in range(self.num_envs)]
            if self.collision_sensitivity > 0:
                inv_spec, _, _ = _build_pick_place_spec(
                    sim_dt=self.sim_dt,
                    gravity_mode="subtick_ff",
                    noslip_mode="off",
                    object_mass_kg=self.object_mass_kg,
                    servo_lag=None,
                )
                inv_model = inv_spec.compile()
                if joint_dynamics is not None:
                    inject_joint_dynamics(inv_model, joint_dynamics, robot=PICK_PLACE_ROBOT)
                inv_model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
                inv_model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_LIMIT)
                inv_model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_EQUALITY)
                self._inv_model = inv_model
                self._inv_data = mujoco.MjData(inv_model)
                self._collision_detector = BatchedCurrentCollisionDetector(
                    self.num_envs, PICK_PLACE_ROBOT, 6, sensitivity=self.collision_sensitivity
                )

        # Torch buffers / task state.
        self.rng = np.random.default_rng(int(seed))
        self.workspace_lower = torch.tensor(
            WORKSPACE_LOWER, device=self.device, dtype=torch.float32
        )
        self.workspace_upper = torch.tensor(
            WORKSPACE_UPPER, device=self.device, dtype=torch.float32
        )
        self.spawn_xy_lower = torch.tensor(SPAWN_XY_LOWER, device=self.device, dtype=torch.float32)
        self.spawn_xy_upper = torch.tensor(SPAWN_XY_UPPER, device=self.device, dtype=torch.float32)
        self.target_xy = torch.tensor(
            [[TARGET_X, TARGET_Y]], device=self.device, dtype=torch.float32
        )
        self.home_q = torch.tensor(self.home_q_np, device=self.device, dtype=torch.float32)
        self.home_ee = torch.tensor([HOME_EE_POS], device=self.device, dtype=torch.float32)

        self.episode_length_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.episode_id = torch.full_like(self.episode_length_buf, -1)
        self.scenario_id = torch.full_like(self.episode_length_buf, -1)
        self.ee_setpoint = self.home_ee.repeat(self.num_envs, 1)
        self.q_target_np = np.broadcast_to(self.home_q_np[None, :], (self.num_envs, 6)).copy()
        self.gap_cmd = torch.full(
            (self.num_envs,), self.pre_grasp_gap_m, device=self.device, dtype=torch.float32
        )
        self.forces = torch.zeros(self.num_envs, 2, device=self.device, dtype=torch.float32)
        self.obs_forces = torch.zeros_like(self.forces)
        self.table_force = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.prev_raw_table_force = torch.zeros_like(self.table_force)
        self.robot_table_force = torch.zeros_like(self.table_force)
        self.robot_table_contact = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.last_actions = torch.zeros(
            self.num_envs, self.num_actions, device=self.device, dtype=torch.float32
        )
        self.ep_return = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.contact_rewarded = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.touchdown_rewarded = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.place_rewarded = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.pre_lift_grip_steps = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.ik_rejects = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.fixed_spawns: np.ndarray | None = None
        self.fixed_cursor = 0
        self.extras: dict[str, Any] = {}

        self.metrics = PickPlaceMetrics(
            self.num_envs,
            self.device,
            ctrl_dt=self.ctrl_dt,
            target_tol=self.place_success_dist_m,
            drag_limit=self.drag_limit_m,
            tilt_limit=self.tilt_limit_deg,
            hold_steps=self.success_hold_steps,
            place_clearance=self.place_clearance_m,
            release_max_height=self.release_max_height_m,
            press_limit=self.press_limit_m,
        )

        self.cfg: dict[str, Any] = {
            "task_name": "pick_place",
            "env_version": PICK_PLACE_ENV_VERSION,
            "num_envs": self.num_envs,
            "num_obs": self.num_obs,
            "num_actions": self.num_actions,
            "control": PICK_PLACE_CONTROL,
            "action_contract": PICK_PLACE_ACTION_CONTRACT,
            "ctrl_dt": self.ctrl_dt,
            "sim_rate_hz": self.sim_rate_hz,
            "substeps": self.substeps,
            "episode_length_s": float(episode_length_s),
            "action_scale": self.action_scale,
            "action_clip": self.action_clip,
            "gap_action_scale": self.gap_action_scale,
            "setpoint_leash_m": self.setpoint_leash_m,
            "pre_grasp_gap_m": self.pre_grasp_gap_m,
            "close_floor_gap_m": self.close_floor_gap_m,
            "reward_gamma": self.reward_gamma,
            "place_clearance_m": self.place_clearance_m,
            "release_max_height_m": self.release_max_height_m,
            "press_limit_m": self.press_limit_m,
            "near_table_m": self.near_table_m,
            "max_near_table_descent_m_s": self.max_near_table_descent_m_s,
            "table_overload_margin_n": self.table_overload_margin_n,
            "place_success_dist_m": self.place_success_dist_m,
            "drag_limit_m": self.drag_limit_m,
            "tilt_limit_deg": self.tilt_limit_deg,
            "success_hold_steps": self.success_hold_steps,
            "spawn_xy_lower": list(SPAWN_XY_LOWER),
            "spawn_xy_upper": list(SPAWN_XY_UPPER),
            "workspace_lower": list(WORKSPACE_LOWER),
            "workspace_upper": list(WORKSPACE_UPPER),
            "obj_mass_kg": self.object_mass_kg,
            "g2_speed_percent": self.g2_speed_percent,
            "g2_force_percent": self.g2_force_percent,
            "obj_ang_frame": self.obj_ang_frame,
            "noslip_mode": self.noslip_mode,
            "requested_gravity_mode": self.requested_gravity_mode,
            "gravity_mode": self.gravity_mode,
            "nthread": self.nthread,
            "servo_lag": self.servo_lag_config.as_dict(),
            "collision_sensitivity": self.collision_sensitivity,
        }

        self.reset()
        ee0, _ = self.get_ee_pos_vel()
        lp0, rp0 = self.get_pad_centers()
        flange_to_pad_z = float((ee0[:, 2] - 0.5 * (lp0[:, 2] + rp0[:, 2])).mean().item())
        self.pre_lift_flange_floor_z = PRE_LIFT_PAD_FLOOR_Z + flange_to_pad_z
        self.touchdown_ref_ee_z = self.pre_lift_flange_floor_z + TOUCHDOWN_REF_MARGIN_Z

    @property
    def last_collision_result(self) -> BatchedCollisionCheckResult | None:
        return self._last_collision_result

    @property
    def collision_trigger_count(self) -> NDArray[np.int64]:
        """Count of distinct C31 collision trigger events (rising edges) per environment."""
        return self._collision_trigger_count

    @property
    def collision_active_steps(self) -> NDArray[np.int64]:
        """Total physics substeps spent above C31 trigger threshold per environment."""
        return self._collision_active_steps

    @property
    def collision_active_duration_s(self) -> FloatArray:
        """Total simulated duration (seconds) spent above C31 trigger threshold per environment."""
        return self._collision_active_duration_s

    def _qpos_view(self) -> FloatArray:
        return self._state[:, self._q_off : self._q_off + self._nq]

    def _qvel_view(self) -> FloatArray:
        return self._state[:, self._v_off : self._v_off + self._nv]

    def get_ee_pos_vel(self) -> tuple[torch.Tensor, torch.Tensor]:
        q_arm = self._qpos_view()[:, self.arm_qpos_ids]
        qd_arm = self._qvel_view()[:, self.arm_dof_ids]
        pos, _rot, J = self.flange_kin.pose_and_jacobian(q_arm)
        vel = np.einsum("bij,bj->bi", J[:, :3, :], qd_arm)
        return (
            torch.as_tensor(pos.astype(np.float32), device=self.device),
            torch.as_tensor(vel.astype(np.float32), device=self.device),
        )

    def get_pad_centers(self) -> tuple[torch.Tensor, torch.Tensor]:
        qp = self._qpos_view()
        lp = self.left_pad_fk.site_positions(qp)
        rp = self.right_pad_fk.site_positions(qp)
        return (
            torch.as_tensor(lp.astype(np.float32), device=self.device),
            torch.as_tensor(rp.astype(np.float32), device=self.device),
        )

    def get_obj_pos_quat(self) -> tuple[torch.Tensor, torch.Tensor]:
        c = self._qpos_view()[:, self.cube_qpos_adr : self.cube_qpos_adr + 7]
        return (
            torch.as_tensor(c[:, :3].astype(np.float32), device=self.device),
            torch.as_tensor(c[:, 3:7].astype(np.float32), device=self.device),
        )

    def get_obj_vel_ang(self) -> tuple[torch.Tensor, torch.Tensor]:
        cv = self._qvel_view()[:, self.cube_qvel_adr : self.cube_qvel_adr + 6]
        lin_vel = cv[:, :3]
        ang_local = cv[:, 3:6]
        if self.obj_ang_frame == "world":
            # MuJoCo mjJNT_FREE qvel[3:6] is angular velocity in body-local frame;
            # rotate by cube world quaternion (w, x, y, z) to match world-frame get_ang().
            q = self._qpos_view()[:, self.cube_qpos_adr + 3 : self.cube_qpos_adr + 7]
            q_norm = np.linalg.norm(q, axis=-1, keepdims=True)
            qn = np.where(
                q_norm > 1e-12, q / np.maximum(q_norm, 1e-12), np.array([[1.0, 0.0, 0.0, 0.0]])
            )
            qw = qn[:, 0:1]
            qxyz = qn[:, 1:4]
            t = 2.0 * np.cross(qxyz, ang_local)
            ang = ang_local + qw * t + np.cross(qxyz, t)
        else:
            ang = ang_local
        return (
            torch.as_tensor(lin_vel.astype(np.float32), device=self.device),
            torch.as_tensor(ang.astype(np.float32), device=self.device),
        )

    def measured_gap_np(self) -> FloatArray:
        qp = self._qpos_view()
        lp = self.left_pad_fk.site_positions(qp)
        rp = self.right_pad_fk.site_positions(qp)
        return np.linalg.norm(rp - lp, axis=-1)

    def measured_gap(self) -> torch.Tensor:
        return torch.as_tensor(self.measured_gap_np().astype(np.float32), device=self.device)

    def set_evaluation_spawns(self, xy: Any) -> tuple[torch.Tensor, dict[str, Any]]:
        self.fixed_spawns = np.asarray(xy, dtype=np.float64)
        self.fixed_cursor = 0
        return self.reset()

    def reset(self) -> tuple[torch.Tensor, dict[str, Any]]:
        self.reset_idx(np.arange(self.num_envs, dtype=np.intp))
        self.extras = {}
        return self.get_observations(), self.extras

    def reset_idx(self, envs_idx: np.ndarray | torch.Tensor) -> None:
        idx_np = normalize_env_indices(envs_idx, self.num_envs)
        n = int(idx_np.size)
        if n == 0:
            return
        drive = float(gripper_g2_gap_m_to_sim_drive(self.pre_grasp_gap_m))

        if self.fixed_spawns is None:
            lo = np.asarray(SPAWN_XY_LOWER, dtype=np.float64)
            hi = np.asarray(SPAWN_XY_UPPER, dtype=np.float64)
            xy_np = lo + self.rng.random((n, 2)) * (hi - lo)
            scen_np = np.full(n, -1, dtype=np.int64)
        else:
            samples = np.arange(self.fixed_cursor, self.fixed_cursor + n, dtype=np.int64)
            xy_np = self.fixed_spawns[samples % len(self.fixed_spawns)]
            scen_np = samples
            self.fixed_cursor += n

        for pos_i, env_i in enumerate(idx_np.tolist()):
            d = self._datas[env_i] if self.gravity_mode == "subtick_ff" else self._tmp_data
            mujoco.mj_resetData(self.model, d)
            d.qpos[self.arm_qpos_ids] = self.home_q_np
            d.qpos[self.gripper_qpos_ids] = drive
            d.qpos[self.cube_qpos_adr : self.cube_qpos_adr + 3] = [
                xy_np[pos_i, 0],
                xy_np[pos_i, 1],
                CUBE_REST_Z,
            ]
            d.qpos[self.cube_qpos_adr + 3 : self.cube_qpos_adr + 7] = [1.0, 0.0, 0.0, 0.0]
            d.ctrl[self.arm_act_ids] = self.home_q_np
            d.ctrl[self.gripper_act_id] = drive
            if self._has_history:
                seed_mujoco_actuator_history(
                    self.model, d, self.arm_act_ids.tolist(), self.home_q_np
                )
            mujoco.mj_forward(self.model, d)
            mujoco.mj_getState(self.model, d, self._state[env_i], self._state_spec)
            self._sensordata[env_i] = 0.0

        self.g2_controller.reset(idx_np, position_mm=self.pre_grasp_gap_m * 1000.0)
        self.g2_controller.command(
            self.pre_grasp_gap_m * 1000.0,
            self.g2_speed_percent,
            self.g2_force_percent,
            envs_idx=idx_np,
        )
        if self.servo_lag_filter is not None:
            self.servo_lag_filter.reset(envs_idx=idx_np, initial_q=self.home_q_np)
        if self._collision_detector is not None:
            self._collision_detector.reset(env_ids=idx_np)
        self._collision_trigger_count[idx_np] = 0
        self._collision_active_steps[idx_np] = 0
        self._collision_active_duration_s[idx_np] = 0.0
        self._collision_prev_triggered[idx_np] = False
        if n == self.num_envs:
            self._last_collision_result = None
        self.q_target_np[idx_np] = self.home_q_np

        idx_t = torch.as_tensor(idx_np, device=self.device, dtype=torch.long)
        ee_now, _ = self.get_ee_pos_vel()
        self.metrics.reset(
            idx_t, torch.as_tensor(xy_np.astype(np.float32), device=self.device), ee_now[idx_t, 2]
        )
        self.scenario_id[idx_t] = torch.as_tensor(scen_np, device=self.device, dtype=torch.long)
        self.episode_id[idx_t] += 1
        for buf in (
            self.episode_length_buf,
            self.ep_return,
            self.contact_rewarded,
            self.touchdown_rewarded,
            self.place_rewarded,
            self.pre_lift_grip_steps,
            self.ik_rejects,
            self.table_force,
            self.prev_raw_table_force,
            self.robot_table_force,
        ):
            buf[idx_t] = 0
        self.robot_table_contact[idx_t] = False
        self.gap_cmd[idx_t] = self.pre_grasp_gap_m
        self.forces[idx_t] = 0.0
        self.obs_forces[idx_t] = 0.0
        self.last_actions[idx_t] = 0.0
        self.ee_setpoint[idx_t] = ee_now[idx_t]

    def _apply_action(
        self, actions: torch.Tensor, current_measured_gap: torch.Tensor
    ) -> FloatArray:
        ee, _ = self.get_ee_pos_vel()
        base_setpoint = self.ee_setpoint
        obj_pos, obj_quat = self.get_obj_pos_quat()
        height = cube_clearance(obj_pos, obj_quat).clamp(min=0)
        in_target_xy = (
            torch.linalg.vector_norm(obj_pos[:, :2] - self.target_xy, dim=-1)
            <= self.metrics.target_tol
        )
        at_release_table = (
            self.metrics.ever_lifted_clear
            & in_target_xy
            & (height <= self.metrics.release_max_height)
            & (
                self.metrics.touchdown_seen
                | self.metrics.release_confirmed
                | (height <= self.metrics.place_clearance)
            )
        )

        pre_lift = ~self.metrics.ever_lifted_clear
        if bool(pre_lift.any()):
            gripping_pre_lift = pre_lift & (
                (self.metrics.contact_steps >= 3) | self.metrics.ever_carried
            )
            pre_lift_min_sp_z = torch.where(
                gripping_pre_lift,
                torch.maximum(base_setpoint[:, 2], ee[:, 2]).clamp(
                    min=self.pre_lift_flange_floor_z
                ),
                torch.full_like(ee[:, 2], self.pre_lift_flange_floor_z),
            )
            base_setpoint = base_setpoint.clone()
            base_setpoint[:, 2] = torch.where(
                pre_lift, torch.maximum(base_setpoint[:, 2], pre_lift_min_sp_z), base_setpoint[:, 2]
            )
            actions = actions.clone()
            actions[:, 2] = torch.where(
                gripping_pre_lift, actions[:, 2].clamp(min=0.0), actions[:, 2]
            )
            lift_off_xy_damp = gripping_pre_lift & (height < 0.015)
            actions[:, :2] = torch.where(
                lift_off_xy_damp[:, None], actions[:, :2] * 0.35, actions[:, :2]
            )

        near_place = self.metrics.ever_lifted_clear & (height <= self.near_table_m)
        table_sp_z = torch.zeros_like(ee[:, 2])
        if bool(near_place.any()):
            table_ee_z = torch.maximum(self.metrics.touchdown_ee_z, ee[:, 2] - height)
            table_sp_z = table_ee_z
            sp_z = torch.where(
                near_place,
                torch.maximum(base_setpoint[:, 2], torch.maximum(table_sp_z, ee[:, 2] - 0.0012)),
                base_setpoint[:, 2],
            )
            base_setpoint = base_setpoint.clone()
            base_setpoint[:, 2] = sp_z
            near_dz_limit = 0.015 * self.ctrl_dt
            dz_cmd = (actions[:, 2] * self.action_scale).clamp(
                min=-near_dz_limit
            ) / self.action_scale
            dz_cmd = torch.where(
                at_release_table, dz_cmd.clamp(max=near_dz_limit / self.action_scale), dz_cmd
            )
            dz_cmd = torch.where(
                at_release_table & (actions[:, 2] <= 0.3), torch.zeros_like(dz_cmd), dz_cmd
            )
            actions = actions.clone()
            actions[:, 2] = torch.where(near_place, dz_cmd, actions[:, 2])
            hold_xy = at_release_table & (~self.metrics.release_confirmed)
            actions[:, :2] = torch.where(hold_xy[:, None], actions[:, :2] * 0.25, actions[:, :2])

        # Outer-margin soft pull keeps targets well inside reachable IK envelope.
        base_setpoint = base_setpoint.clone()
        dx_lo = (0.275 - base_setpoint[:, 0]).clamp(min=0.0)
        dx_hi = (base_setpoint[:, 0] - 0.515).clamp(min=0.0)
        base_setpoint[:, 0] = base_setpoint[:, 0] + 0.16 * dx_lo - 0.16 * dx_hi
        dy_lo = (-0.215 - base_setpoint[:, 1]).clamp(min=0.0)
        dy_hi = (base_setpoint[:, 1] - 0.315).clamp(min=0.0)
        base_setpoint[:, 1] = base_setpoint[:, 1] + 0.16 * dy_lo - 0.16 * dy_hi
        r_sp = torch.linalg.vector_norm(base_setpoint[:, :2], dim=-1, keepdim=True).clamp(min=1e-9)
        r_pull = (r_sp - 0.542).clamp(min=0.0) * 0.22
        base_setpoint[:, :2] = base_setpoint[:, :2] * ((r_sp - r_pull).clamp(min=0.0) / r_sp)
        z_soft_ceil = torch.where(~self.metrics.ever_lifted_clear, 0.304, 0.262)
        dz_hi = (base_setpoint[:, 2] - z_soft_ceil).clamp(min=0.0)
        base_setpoint[:, 2] = base_setpoint[:, 2] - 0.16 * dz_hi

        target = base_setpoint + actions[:, :3] * self.action_scale
        target[:, 0] = target[:, 0].clamp(min=0.225, max=0.550)
        target[:, 1] = target[:, 1].clamp(min=-0.252, max=0.350)
        r_xy = torch.linalg.vector_norm(target[:, :2], dim=-1, keepdim=True).clamp(min=1e-9)
        target[:, :2] = target[:, :2] * (0.568 / r_xy).clamp(max=1.0)
        target[:, 2] = torch.where(
            ~self.metrics.ever_lifted_clear,
            target[:, 2].clamp(min=self.pre_lift_flange_floor_z, max=0.340),
            target[:, 2].clamp(max=0.305),
        )
        target[:, 2] = torch.where(
            near_place, torch.maximum(target[:, 2], table_sp_z), target[:, 2]
        )
        target = torch.maximum(torch.minimum(target, self.workspace_upper), self.workspace_lower)
        delta = target - ee
        scale = (
            self.setpoint_leash_m
            / torch.linalg.vector_norm(delta, dim=-1, keepdim=True).clamp(min=1e-9)
        ).clamp(max=1.0)
        moving = (actions[:, :3] != 0).any(-1) | (base_setpoint != self.ee_setpoint).any(-1)
        target = torch.where(moving[:, None], ee + delta * scale, base_setpoint)

        target_np = target.detach().to(device="cpu", dtype=torch.float64).numpy()
        q_sol_np, reject_np = self.arm_ik.solve(target_np, self.ee_quat_wxyz_np, self.q_target_np)
        reject_t = torch.as_tensor(reject_np, device=self.device, dtype=torch.bool)
        self.ik_rejects += reject_t.float()
        accepted_t = moving & (~reject_t)
        accepted_np = accepted_t.detach().cpu().numpy()
        self.ee_setpoint = torch.where(accepted_t[:, None], target, base_setpoint)

        q_prev_np = self.q_target_np.copy()
        self.q_target_np = np.where(accepted_np[:, None], q_sol_np, self.q_target_np)

        base_gap = self.gap_cmd
        gap_act = actions[:, 3]
        opening_at_table = (
            at_release_table & (actions[:, 3] > 0) & (self.gap_cmd < current_measured_gap)
        )
        base_gap = torch.where(opening_at_table, current_measured_gap, base_gap)
        unclamping_at_table = at_release_table & (
            (base_gap >= current_measured_gap - 5e-4)
            | (self.metrics.release_confirmed & (~self.metrics.high_release))
        )
        gap_act = torch.where(unclamping_at_table, gap_act.clamp(min=0.0), gap_act)
        self.gap_cmd = (base_gap + gap_act * self.gap_action_scale).clamp(
            self.close_floor_gap_m, GRIPPER_G2_OPEN_GAP_M
        )
        self.g2_controller.command(
            self.gap_cmd.detach().cpu().numpy() * 1000.0,
            self.g2_speed_percent,
            self.g2_force_percent,
        )
        return q_prev_np

    def _step_physics(self, q_prev_np: FloatArray) -> None:
        if self.gravity_mode == "subtick_ff":
            self._step_physics_subtick_ff(q_prev_np)
            return
        assert self._pool is not None
        flt = self.servo_lag_filter
        for tick in range(1, self.n_phys_steps + 1):
            alpha = float(tick) / float(self.n_phys_steps)
            q_sub = q_prev_np + alpha * (self.q_target_np - q_prev_np)
            q_arm_ctrl = flt.step(q_sub, dt_s=self.tick_dt).ctrl_q if flt is not None else q_sub

            qp = self._qpos_view()
            qv = self._qvel_view()
            g_out = self.g2_controller.update(
                qp[:, self.gripper_driver_qadr],
                qv[:, self.gripper_driver_vadr],
                self.tick_dt,
                measured_gap_mm=self.measured_gap_np() * 1000.0,
            )
            grip_ctrl = g_out.position_rad + self._g2_vel_bias_gain * g_out.velocity_rad_s

            self._ctrl_tick[:, :, self.arm_act_ids] = q_arm_ctrl[:, None, :]
            self._ctrl_tick[:, :, self.gripper_act_id] = grip_ctrl[:, None]
            self._pool.rollout(
                self.model,
                self._datas,
                self._state,
                self._ctrl_tick,
                nstep=self.substeps,
                state=self._state_tick,
                sensordata=self._sensor_tick,
            )
            self._state[:] = self._state_tick[:, -1, :]
            self._sensordata[:] = self._sensor_tick[:, -1, :]

    def _step_physics_subtick_ff(self, q_prev_np: FloatArray) -> None:
        flt = self.servo_lag_filter
        det = self._collision_detector
        inv_m = self._inv_model
        inv_d = self._inv_data
        m = self.model
        tau_real = np.empty((self.num_envs, 6), dtype=np.float64) if det is not None else None
        tau_theory = np.empty((self.num_envs, 6), dtype=np.float64) if det is not None else None
        qvel_fb = np.empty((self.num_envs, 6), dtype=np.float64) if det is not None else None

        for tick in range(1, self.n_phys_steps + 1):
            alpha = float(tick) / float(self.n_phys_steps)
            q_sub = q_prev_np + alpha * (self.q_target_np - q_prev_np)
            q_arm_ctrl = flt.step(q_sub, dt_s=self.tick_dt).ctrl_q if flt is not None else q_sub

            q_drv = np.array(
                [d.qpos[self.gripper_driver_qadr] for d in self._datas], dtype=np.float64
            )
            v_drv = np.array(
                [d.qvel[self.gripper_driver_vadr] for d in self._datas], dtype=np.float64
            )
            qp_live = np.asarray([d.qpos for d in self._datas], dtype=np.float64)
            lp_live = self.left_pad_fk.site_positions(qp_live)
            rp_live = self.right_pad_fk.site_positions(qp_live)
            gap_mm = np.linalg.norm(rp_live - lp_live, axis=-1) * 1000.0
            g_out = self.g2_controller.update(q_drv, v_drv, self.tick_dt, measured_gap_mm=gap_mm)
            grip_ctrl = g_out.position_rad + self._g2_vel_bias_gain * g_out.velocity_rad_s

            for _sub in range(self.substeps):
                for i in range(self.num_envs):
                    d = self._datas[i]
                    d.ctrl[self.arm_act_ids] = q_arm_ctrl[i]
                    d.ctrl[self.gripper_act_id] = float(grip_ctrl[i])
                    mujoco.mj_step1(m, d)
                    tau_ff = d.qfrc_bias[self.arm_dof_ids].copy()
                    d.qfrc_applied[self.arm_dof_ids] = tau_ff
                    if det is not None:
                        q_pre = d.qpos.copy()
                        qd_pre = d.qvel.copy()
                    mujoco.mj_step2(m, d)
                    d.qfrc_applied[self.arm_dof_ids] = 0.0
                    if det is not None and inv_m is not None and inv_d is not None:
                        assert (
                            tau_real is not None and tau_theory is not None and qvel_fb is not None
                        )
                        tau_real[i] = tau_ff + d.actuator_force[self.arm_act_ids]
                        # R05: evaluate C31 speed gate using post-step velocity to match ArmCollisionMonitor.
                        qvel_fb[i] = d.qvel[self.arm_dof_ids]
                        inv_d.qpos[:] = q_pre
                        inv_d.qvel[:] = qd_pre
                        inv_d.qacc[:] = d.qacc[:]
                        mujoco.mj_inverse(inv_m, inv_d)
                        tau_theory[i] = inv_d.qfrc_inverse[self.arm_dof_ids]
                if det is not None:
                    assert tau_real is not None and tau_theory is not None and qvel_fb is not None
                    res = det.update(
                        tau_theory, qd_rad_s=qvel_fb, dt_s=self.sim_dt, tau_measured_nm=tau_real
                    )
                    self._last_collision_result = res
                    triggered = np.asarray(res.triggered, dtype=bool)
                    rising = triggered & ~self._collision_prev_triggered
                    if np.any(rising):
                        self._collision_trigger_count += rising.astype(np.int64)
                    if np.any(triggered):
                        self._collision_active_steps += triggered.astype(np.int64)
                        self._collision_active_duration_s += (
                            triggered.astype(np.float64) * self.sim_dt
                        )
                    self._collision_prev_triggered[:] = triggered

        for i in range(self.num_envs):
            mujoco.mj_getState(m, self._datas[i], self._state[i], self._state_spec)
            self._sensordata[i] = self._datas[i].sensordata

    def _potential(self) -> torch.Tensor:
        obj, obj_quat = self.get_obj_pos_quat()
        left, right = self.get_pad_centers()
        pad_mid = (left + right) / 2
        distance = grasp_distance(pad_mid, obj)
        pad_xy_err = torch.linalg.vector_norm((pad_mid - obj)[:, :2], dim=-1)
        dz_band = ((pad_mid[:, 2] - obj[:, 2]).abs() - CUBE_SIZE * 0.4).clamp(min=0)
        height = cube_clearance(obj, obj_quat).clamp(min=0)
        target_error = torch.linalg.vector_norm(obj[:, :2] - self.target_xy, dim=-1)
        current_gap = self.measured_gap()
        grasp_near = torch.exp(-distance / 0.025)
        placed = self.place_rewarded
        grip_force = torch.where(
            self.metrics.ever_lifted_clear,
            (self.forces.amin(-1) / 2).clamp(0, 1),
            0.75 * (self.forces.amin(-1) / 2).clamp(0, 1)
            + 0.25 * (self.forces.amin(-1) / 20).clamp(0, 1),
        )
        grip = grip_force * grasp_near * (~placed).float()
        outside_xy = (pad_xy_err - 0.015).clamp(min=0)
        z_floor = (
            obj[:, 2] + CUBE_SIZE * 0.4 + 0.038 * (1.0 - torch.exp(-(outside_xy / 0.015).square()))
        )
        below_floor = torch.where(
            self.metrics.ever_lifted_clear | (self.forces > 0.2).any(-1),
            0.0,
            (z_floor - pad_mid[:, 2]).clamp(min=0),
        )
        floor_gate = torch.exp(-below_floor / 0.015)
        near_cube = torch.where(
            self.metrics.ever_lifted_clear | (self.forces > 0.2).any(-1),
            1.0,
            torch.exp(-(distance / 0.012).square()),
        )
        at_table = self.metrics.ever_lifted_clear & (
            (height <= self.metrics.release_max_height)
            | self.metrics.touchdown_seen
            | self.metrics.release_confirmed
        )
        at_target_table = at_table & (target_error <= self.metrics.target_tol)
        over_open = torch.where(
            at_target_table,
            0.0,
            0.65 * (current_gap - self.pre_grasp_gap_m).clamp(min=0)
            + 0.35 * (self.gap_cmd - self.pre_grasp_gap_m).clamp(min=0),
        )
        early_close = (
            (self.pre_grasp_gap_m - torch.minimum(current_gap, self.gap_cmd))
            / (self.pre_grasp_gap_m - self.close_floor_gap_m)
        ).clamp(0, 1)
        cmd_close = (
            (self.pre_grasp_gap_m - self.gap_cmd) / (self.pre_grasp_gap_m - self.close_floor_gap_m)
        ).clamp(0, 1)
        meas_close = (
            (self.pre_grasp_gap_m - current_gap) / (self.pre_grasp_gap_m - CUBE_SIZE)
        ).clamp(0, 1)
        close_progress = torch.where(
            at_target_table,
            1.0,
            torch.where(
                self.metrics.ever_lifted_clear, meas_close, 0.65 * meas_close + 0.35 * cmd_close
            ),
        )
        pregrasp_gap = (
            0.62 * (1.0 - (1.0 - near_cube).square() * early_close)
            + 0.38 * near_cube * close_progress
        ) * torch.exp(-over_open / 0.010)
        approach_kernel = (
            0.35 * torch.exp(-pad_xy_err / 0.22 - dz_band / 0.06)
            + 0.65 * torch.exp(-distance / 0.045)
        ) * floor_gate
        pregrasp_kernel = 1.125 * torch.exp(-distance / 0.040) * pregrasp_gap * floor_gate
        target_near = torch.exp(-target_error / 0.04)
        place_approach = 0.70 * target_near + 0.30 * torch.exp(-target_error / 0.24)
        target_zone = torch.exp(-(target_error - 0.015).clamp(min=0) / 0.04)
        lifted = self.metrics.ever_lifted_clear.float()
        place_height_err = (height - self.metrics.place_clearance).clamp(min=0)
        both_clear = (self.forces < 0.1).all(-1).float()
        released_clear = self.metrics.release_confirmed.float() * both_clear
        meas_open = ((current_gap - CUBE_SIZE) / (self.pre_grasp_gap_m - CUBE_SIZE)).clamp(0, 1)
        ee, _ = self.get_ee_pos_vel()
        ref_ee_z = torch.where(
            self.metrics.touchdown_ee_z > 0, self.metrics.touchdown_ee_z, self.touchdown_ref_ee_z
        )
        has_td_ref = ((self.metrics.touchdown_ee_z > 0) | self.metrics.release_confirmed) & at_table
        ee_sink = torch.where(has_td_ref, (ref_ee_z - ee[:, 2] - 0.0025).clamp(min=0), 0.0)
        post_td_pose = torch.exp(-ee_sink / 0.0015)
        table_guard = post_td_pose * torch.where(placed, released_clear, 1.0)
        place_zone = lifted * target_zone * torch.exp(-place_height_err / 0.005) * table_guard
        cmd_open = (
            (self.gap_cmd - self.close_floor_gap_m)
            / (self.pre_grasp_gap_m - self.close_floor_gap_m)
        ).clamp(0, 1)
        action_open = (0.5 * (self.last_actions[:, 3] + 1.0)).clamp(0, 1)
        open_drive = 0.65 * cmd_open + 0.35 * action_open
        release_zone = place_zone * torch.maximum(open_drive, meas_open)
        approach_term = torch.maximum(
            approach_kernel * torch.where(at_table, table_guard, 1.0), release_zone
        )
        pregrasp = torch.maximum(
            pregrasp_kernel * torch.where(at_table, table_guard, 1.0), 1.125 * release_zone
        )
        grasp_or_place = torch.maximum(grip * torch.where(at_table, post_td_pose, 1.0), place_zone)
        hold_progress = (self.metrics.hold_steps.float() / self.metrics.required_hold_steps).clamp(
            0, 1
        )
        init_target_dist = torch.linalg.vector_norm(self.metrics.spawn_xy - self.target_xy, dim=-1)
        max_lift = (self.metrics.max_held_z - CUBE_REST_Z).clamp(0, SAFE_LIFT_Z - CUBE_REST_Z)
        current_lift = torch.where(
            (self.forces > 0.05).all(-1), height.clamp(0, SAFE_LIFT_Z - CUBE_REST_Z), 0.0
        )
        lift_progress = torch.where(
            self.metrics.ever_lifted_clear, max_lift, 0.75 * current_lift + 0.25 * max_lift
        )
        gripping_pre_lift = (~self.metrics.ever_lifted_clear) & (
            (self.metrics.contact_steps >= 3) | self.metrics.ever_carried
        )
        lift_action_up = (0.5 * (self.last_actions[:, 2] + 1.0)).clamp(0, 1)
        lift_drive = torch.where(
            self.metrics.ever_lifted_clear, 1.0, gripping_pre_lift.float() * lift_action_up
        )
        transit_xy_progress = (init_target_dist - target_error).clamp(min=-0.50)
        excess_height = (height - (SAFE_LIFT_Z - CUBE_REST_Z)).clamp(min=0)
        s = self.reward_scales
        return (
            float(s.get("approach_potential", 8)) * approach_term
            + float(s.get("pregrasp_potential", 4)) * pregrasp
            + float(s.get("grasp_potential", 4)) * grasp_or_place
            + float(s.get("lift_potential", 40)) * lift_progress
            + float(s.get("lift_drive_potential", 1.2)) * lift_drive
            + float(s.get("transit_potential", 8))
            * lifted
            * (transit_xy_progress - 1.8 * excess_height)
            + float(s.get("place_potential", 9))
            * lifted
            * (
                place_approach / (1 + place_height_err / 0.08)
                + 0.45 * target_zone * torch.exp(-place_height_err / 0.045)
            )
            + float(s.get("release_potential", 8)) * place_zone * open_drive
            + float(s.get("hold_potential", 8))
            * (0.5 * place_zone * meas_open + 0.5 * hold_progress)
        )

    def _lift_only_potential(self) -> torch.Tensor:
        obj, obj_quat = self.get_obj_pos_quat()
        height = cube_clearance(obj, obj_quat).clamp(min=0)
        max_lift = (self.metrics.max_held_z - CUBE_REST_Z).clamp(0, SAFE_LIFT_Z - CUBE_REST_Z)
        current_lift = torch.where(
            (self.forces > 0.05).all(-1), height.clamp(0, SAFE_LIFT_Z - CUBE_REST_Z), 0.0
        )
        lift_progress = torch.where(
            self.metrics.ever_lifted_clear, max_lift, 0.75 * current_lift + 0.25 * max_lift
        )
        return float(self.reward_scales.get("lift_potential", 40)) * lift_progress

    def _action_penalty(self, raw_actions: torch.Tensor) -> torch.Tensor:
        # R02: return positive cost so step()'s ``reward -= action_penalty`` penalizes actions and clipping excess.
        bounded = raw_actions.clamp(-self.action_clip, self.action_clip)
        excess = (raw_actions - bounded).clamp(-5.0, 5.0)
        return float(self.reward_scales.get("action_penalty", 0.001)) * (bounded * bounded).sum(
            -1
        ) + float(self.reward_scales.get("action_saturation_penalty", 0.05)) * (
            excess * excess
        ).sum(-1)

    def step(
        self, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        if actions.shape != (self.num_envs, self.num_actions) or not torch.isfinite(actions).all():
            raise ValueError("actions must be finite with shape (num_envs, 4)")
        action_penalty = self._action_penalty(actions)
        actions = actions.clamp(-self.action_clip, self.action_clip)
        old_potential = self._potential()
        q_prev_np = self._apply_action(actions, self.measured_gap())
        self._step_physics(q_prev_np)
        self.episode_length_buf += 1
        self.total_env_steps += self.num_envs
        self.last_actions = actions.clone()

        # Contact forces from native MuJoCo mjSENS_CONTACT netforce sensors.
        fl = np.linalg.norm(self._sensordata[:, self._s_left + 1 : self._s_left + 4], axis=-1)
        fr = np.linalg.norm(self._sensordata[:, self._s_right + 1 : self._s_right + 4], axis=-1)
        # table=body1, cube=body2 -> +fz is upward normal support exerted by table on cube.
        raw_table_np = np.maximum(self._sensordata[:, self._s_table_cube + 3], 0.0)
        rt_force_np = np.linalg.norm(
            self._sensordata[:, self._s_table_robot + 1 : self._s_table_robot + 4], axis=-1
        )
        rt_contact_np = self._sensordata[:, self._s_table_robot] > 0.5

        self.forces = torch.as_tensor(
            np.stack([fl, fr], axis=-1).astype(np.float32), device=self.device
        )
        self.obs_forces = self.forces
        raw_table_force = torch.as_tensor(raw_table_np.astype(np.float32), device=self.device)
        self.robot_table_force = torch.as_tensor(rt_force_np.astype(np.float32), device=self.device)
        self.robot_table_contact = torch.as_tensor(
            rt_contact_np, device=self.device, dtype=torch.bool
        )

        ee, ee_vel = self.get_ee_pos_vel()
        obj, obj_quat = self.get_obj_pos_quat()
        obj_vel, _obj_ang = self.get_obj_vel_ang()
        substep_alias = (
            (raw_table_force == 0)
            & (self.prev_raw_table_force > SUPPORT_FORCE_N)
            & (cube_clearance(obj, obj_quat) <= 0.0)
            & (obj_vel[:, 2].abs() < 0.01)
        )
        self.table_force = torch.where(substep_alias, self.prev_raw_table_force, raw_table_force)
        self.prev_raw_table_force = raw_table_force.clone()

        status = self.metrics.update(
            obj,
            obj_quat,
            self.forces,
            obj_vel,
            self.measured_gap(),
            ee_z=ee[:, 2],
            table_force=self.table_force,
            robot_table_force=self.robot_table_force,
            robot_table_contact=self.robot_table_contact,
        )
        success = status["success"]
        failed = (
            status["drag_failed"]
            | status["tilt_failed"]
            | status["dropped"]
            | status["press_failed"]
            | status["high_release"]
            | status["collision_failed"]
        )
        timeout = self.episode_length_buf >= self.max_episode_length
        done = success | failed | timeout
        s = self.reward_scales
        left, right = self.get_pad_centers()
        pad_mid = (left + right) / 2
        in_vertical_grasp_band = (pad_mid[:, 2] - obj[:, 2]).abs() <= CUBE_SIZE * 0.4 + 1e-4
        first_contact = (
            status["stable_contact"]
            & (~self.contact_rewarded)
            & status["quality_ok"]
            & in_vertical_grasp_band
        )
        self.contact_rewarded |= first_contact
        first_place = (
            status["first_release"]
            & status["in_target_xy"]
            & (~self.metrics.high_release)
            & (~self.place_rewarded)
        )
        self.place_rewarded |= first_place
        raw_potential = self._potential()
        lift_only_potential = self._lift_only_potential()
        at_table_target_touchdown = (
            self.metrics.ever_lifted_clear
            & (self.metrics.touchdown_seen | self.metrics.release_confirmed | self.place_rewarded)
            & (self.metrics.target_error <= 0.060)
            & (~status["collision_failed"])
        )
        post_lift_timeout = (
            timeout
            & self.metrics.ever_lifted_clear
            & (~failed)
            & (~success)
            & (~at_table_target_touchdown)
        )
        post_lift_noncol_fail = (
            failed
            & self.metrics.ever_lifted_clear
            & (~status["collision_failed"])
            & (~at_table_target_touchdown)
        )
        pre_lift_timeout = timeout & (~failed) & (~success) & (~self.metrics.ever_lifted_clear)
        potential = torch.where(
            done & (~success),
            torch.where(
                at_table_target_touchdown,
                torch.where(
                    self.metrics.release_confirmed | self.place_rewarded,
                    (raw_potential - 0.5).clamp(min=0.0),
                    (raw_potential - 3.5).clamp(min=0.0),
                ),
                torch.where(
                    post_lift_timeout,
                    (raw_potential - 1.5).clamp(min=0.0),
                    torch.where(
                        post_lift_noncol_fail,
                        torch.minimum(raw_potential, torch.full_like(raw_potential, 6.0)),
                        torch.where(pre_lift_timeout, lift_only_potential, 0.0),
                    ),
                ),
            ),
            raw_potential,
        )
        reward = self.reward_gamma * potential - old_potential - float(s.get("step_penalty", 0.005))
        reward += first_contact.float() * float(s.get("first_contact", 3))
        reward += status["first_carry"].float() * float(s.get("first_carry", 3))
        reward += status["first_lift_clear"].float() * float(s.get("first_lift", 6))
        first_target_touchdown = (
            status["first_touchdown"]
            & (~self.touchdown_rewarded)
            & (self.metrics.target_error <= 0.060)
            & status["quality_ok"]
            & (~status["collision_failed"])
        )
        self.touchdown_rewarded |= first_target_touchdown
        td_xy_quality = torch.exp(-(self.metrics.target_error - 0.015).clamp(min=0) / 0.025)
        reward += (
            first_target_touchdown.float()
            * float(s.get("first_touchdown", 8))
            * (0.25 + 0.75 * td_xy_quality)
        )
        reward += first_place.float() * float(s.get("first_place", 10))
        at_release_table = (
            (self.metrics.clearance <= 0.0005)
            | self.metrics.touchdown_seen
            | self.metrics.release_confirmed
        )
        near_held = (
            self.metrics.ever_lifted_clear
            & (self.metrics.clearance < self.near_table_m)
            & (status["any_contact"] | at_release_table)
        )
        descent_limit = torch.where(at_release_table, 0.0, self.max_near_table_descent_m_s)
        fast_descent = (-ee_vel[:, 2] - descent_limit).clamp(min=0)
        lateral_excess = torch.where(
            at_release_table,
            (torch.linalg.vector_norm(ee_vel[:, :2], dim=-1) - 0.02).clamp(min=0),
            0.0,
        )
        reward -= float(s.get("fast_descent_penalty", 10)) * torch.where(
            near_held, fast_descent + lateral_excess, 0
        )
        capped_press = self.metrics.max_press.clamp(max=0.0028)
        prev_press = (self.metrics.max_press - status["press_increment"]).clamp(min=0.0, max=0.0028)
        capped_inc = (capped_press - prev_press).clamp(min=0.0)
        excess_press_inc = (capped_press - 0.0005).clamp(min=0.0) - (prev_press - 0.0005).clamp(
            min=0.0
        )
        reward -= float(s.get("press_penalty", 3000)) * (
            0.25 * capped_inc + 0.75 * excess_press_inc
        )
        reward -= float(s.get("recontact_penalty", 5)) * status["recontact"].float()
        overload = (
            self.table_force - self.object_mass_kg * 9.81 - self.table_overload_margin_n
        ).clamp(min=0.0, max=40.0)
        reward -= (
            float(s.get("table_overload_penalty", 0.1))
            * torch.where(near_held, overload, 0.0)
            * self.ctrl_dt
        )
        reward -= (
            float(s.get("high_release_penalty", 14))
            * (status["first_release"] & self.metrics.high_release).float()
        )
        reward -= (
            float(s.get("robot_table_penalty", 1))
            * self.robot_table_force.clamp(max=150.0)
            * self.ctrl_dt
        )
        reward -= action_penalty
        unreleased_timeout = timeout & (~success) & (~self.metrics.ever_lifted_clear)
        stalled_pre_lift_grip = (
            (~self.metrics.ever_carried)
            & status["stable_contact"]
            & (self.metrics.clearance < 0.015)
        )
        self.pre_lift_grip_steps = torch.where(
            stalled_pre_lift_grip, self.pre_lift_grip_steps + 1, 0
        )
        reward -= (
            float(s.get("pre_lift_stall_penalty", 0.04)) * (self.pre_lift_grip_steps > 30).float()
        )
        pre_lift_clawback = (
            (failed | unreleased_timeout) & (~self.metrics.ever_carried) & self.contact_rewarded
        ).float() * float(s.get("first_contact", 3))
        reward -= pre_lift_clawback
        fail_pen = torch.where(
            self.metrics.ever_lifted_clear,
            torch.where(
                status["collision_failed"],
                float(s.get("failure_penalty", 10)),
                float(s.get("post_lift_failure_penalty", 6.0)),
            ),
            float(s.get("pre_lift_failure_penalty", 4.0)),
        )
        penalized_fail = failed | unreleased_timeout
        reward += float(s.get("success", 40)) * success.float() - fail_pen * penalized_fail.float()
        self.ep_return += reward

        terminal = {
            "success": success.clone(),
            "drag_failed": status["drag_failed"].clone(),
            "tilt_failed": status["tilt_failed"].clone(),
            "dropped": status["dropped"].clone(),
            "press_failed": status["press_failed"].clone(),
            "high_release": self.metrics.high_release.clone(),
            "collision_failed": status["collision_failed"].clone(),
            "timeout": (timeout & ~success & ~failed).clone(),
            "max_drag_mm": self.metrics.max_drag.clone() * 1000,
            "max_tilt_deg": self.metrics.max_tilt_deg.clone(),
            "target_error_mm": self.metrics.target_error.clone() * 1000,
            "release_height_mm": self.metrics.release_height.clone() * 1000,
            "release_confirmed": self.metrics.release_confirmed.clone(),
            "ever_carried": self.metrics.ever_carried.clone(),
            "ever_lifted_clear": self.metrics.ever_lifted_clear.clone(),
            "max_held_clearance_mm": (self.metrics.max_held_z.clone() - CUBE_REST_Z) * 1000,
            "touchdown_seen": self.metrics.touchdown_seen.clone(),
            "touchdown_ee_z_mm": self.metrics.touchdown_ee_z.clone() * 1000,
            "min_ee_z_before_release_mm": self.metrics.min_ee_z.clone() * 1000,
            "press_mm": self.metrics.max_press.clone() * 1000,
            "max_table_force_n": self.metrics.max_table_force.clone(),
            "max_place_table_force_n": self.metrics.max_place_table_force.clone(),
            "max_held_table_force_n": self.metrics.max_held_table_force.clone(),
            "max_robot_table_force_n": self.metrics.max_robot_table_force.clone(),
            "clearance_mm": self.metrics.clearance.clone() * 1000,
            "obj_x": obj[:, 0].clone(),
            "obj_y": obj[:, 1].clone(),
            "obj_z": obj[:, 2].clone(),
            "hold_steps": self.metrics.hold_steps.clone(),
            "return": self.ep_return.clone(),
            "steps": self.episode_length_buf.clone(),
            "spawn_xy": self.metrics.spawn_xy.clone(),
            "episode_id": self.episode_id.clone(),
            "scenario_id": self.scenario_id.clone(),
            "ik_rejects": self.ik_rejects.clone(),
        }
        terminated = done
        truncated = torch.zeros_like(timeout, dtype=torch.bool)
        info: dict[str, Any] = {"episode": {}, "terminal": terminal}
        if bool(done.any()):
            idx = done.nonzero(as_tuple=False).squeeze(-1)
            info["episode"] = {
                k: v[idx].float().mean().item()
                for k, v in terminal.items()
                if v.ndim == 1 and k not in {"episode_id", "scenario_id"}
            }
            info["episode"]["success_rate"] = info["episode"].pop("success")
            if self.collision_sensitivity > 0:
                idx_np = idx.detach().cpu().numpy()
                info["episode"]["c31_triggers"] = float(
                    np.mean(self._collision_trigger_count[idx_np])
                )
            info[TERMINAL_OBSERVATIONS_KEY] = self.get_observations()[idx].detach().clone()
            info[TERMINAL_OBS_ENV_IDS_KEY] = idx.detach().clone()
            self.reset_idx(idx)
        self.extras = info
        return self.get_observations(), reward, terminated, truncated, info

    def get_observations(self) -> torch.Tensor:
        """70 policy inputs matching ufactory_genesis Pick-Place v5 exactly."""
        ee, ee_vel = self.get_ee_pos_vel()
        obj, obj_quat = self.get_obj_pos_quat()
        obj_vel, obj_ang = self.get_obj_vel_ang()
        left, right = self.get_pad_centers()
        target = obj.new_tensor((TARGET_X, TARGET_Y, CUBE_REST_Z)).expand(self.num_envs, 3)
        m = self.metrics
        at_release = m.touchdown_seen | m.release_confirmed
        q_arm = torch.as_tensor(
            self._qpos_view()[:, self.arm_qpos_ids].astype(np.float32), device=self.device
        )
        qd_arm = torch.as_tensor(
            self._qvel_view()[:, self.arm_dof_ids].astype(np.float32), device=self.device
        )
        ee_obs = torch.cat(
            [
                torch.where(m.ever_lifted_clear[:, None], (ee[:, :2] - self.target_xy) / 0.3, 0.0),
                ee[:, 2:3],
            ],
            dim=-1,
        )
        obj_obs = torch.cat([obj[:, :2] - ee[:, :2], obj[:, 2:3]], dim=-1)
        target_obs = torch.where(m.ever_lifted_clear[:, None], (target - obj) / 0.3, 0.0)
        target_obs[:, 2] = torch.where(at_release, 0.0, target_obs[:, 2])
        obs = torch.cat(
            [
                q_arm / math.pi,  # 6
                qd_arm / 2.0,  # 6
                ee_obs,  # 3
                ee_vel / 0.2,  # 3
                obj_obs,  # 3
                obj_quat,  # 4
                obj_vel / 0.2,  # 3
                obj_ang / 2.0,  # 3
                target_obs,  # 3
                (left - obj) / 0.1,  # 3
                (right - obj) / 0.1,  # 3
                self.gap_cmd[:, None] / GRIPPER_G2_OPEN_GAP_M,  # 1
                self.measured_gap()[:, None] / GRIPPER_G2_OPEN_GAP_M,  # 1
                (self.ee_setpoint - ee) / self.setpoint_leash_m,  # 3
                (self.obs_forces / 20.0).clamp(0, 1),  # 2
                m.finger_contact.float(),  # 2
                torch.where(m.ever_lifted_clear, (self.table_force / 20.0).clamp(0, 1), 0.0)[
                    :, None
                ],  # 1
                (self.robot_table_force / 20.0).clamp(0, 1)[:, None],  # 1
                self.last_actions,  # 4
                (m.max_drag / DRAG_LIMIT_M)[:, None],  # 1
                (m.max_tilt_deg / TILT_LIMIT_DEG)[:, None],  # 1
                (m.hold_steps.float() / m.required_hold_steps)[:, None],  # 1
                m.ever_carried[:, None].float(),  # 1
                m.ever_lifted_clear[:, None].float(),  # 1
                (m.max_press / PRESS_LIMIT_M)[:, None],  # 1
                m.touchdown_seen[:, None].float(),  # 1
                torch.where(m.touchdown_seen, (m.touchdown_ee_z - ee[:, 2]) / 0.01, 0.0)[
                    :, None
                ],  # 1
                (m.release_height / RELEASE_MAX_HEIGHT_M)[:, None],  # 1
                m.release_confirmed[:, None].float(),  # 1
                m.high_release[:, None].float(),  # 1
                self.contact_rewarded[:, None].float(),  # 1
                self.place_rewarded[:, None].float(),  # 1
                (1.0 - self.episode_length_buf.float() / self.max_episode_length)[:, None],  # 1
                (
                    (m.max_held_z - CUBE_REST_Z).clamp(0, SAFE_LIFT_Z - CUBE_REST_Z)
                    / (SAFE_LIFT_Z - CUBE_REST_Z)
                )[:, None],  # 1
            ],
            dim=-1,
        )
        if obs.shape != (self.num_envs, self.num_obs):
            raise RuntimeError(f"pick-place observation contract mismatch: {tuple(obs.shape)}")
        return obs

    def close(self) -> None:
        if self._pool is not None:
            self._pool.close()
            self._pool = None


def build_pick_place_env_from_cfg(
    env_cfg: dict[str, Any],
    *,
    num_envs: int,
    device: str | torch.device,
    reward_cfg: dict[str, float] | None = None,
    noslip_mode: NoslipMode | None = None,
    gravity_mode: GravityMode | None = None,
    servo_lag: ServoLagConfig | str | None = None,
    collision_sensitivity: int | None = None,
    nthread: int | None = None,
    seed: int = 1,
) -> MuJoCoPickPlaceEnv:
    """Construct ``MuJoCoPickPlaceEnv`` consistently from ``train_config.yaml`` or saved ``config.yaml`` env section."""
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

    return MuJoCoPickPlaceEnv(
        num_envs=num_envs,
        device=device,
        nthread=int(nthread if nthread is not None else env_cfg.get("nthread", 16)),
        noslip_mode=noslip_mode
        if noslip_mode is not None
        else str(env_cfg.get("noslip_mode", "primal")),  # type: ignore[arg-type]
        gravity_mode=(
            gravity_mode
            if gravity_mode is not None
            else str(env_cfg.get("gravity_mode", "gravcomp"))  # type: ignore[arg-type]
        ),
        servo_lag=resolved_lag,
        collision_sensitivity=int(
            collision_sensitivity
            if collision_sensitivity is not None
            else env_cfg.get("collision_sensitivity", 0)
        ),
        reward_cfg=reward_cfg,
        ctrl_dt=float(env_cfg.get("ctrl_dt", CTRL_DT)),
        sim_rate_hz=float(env_cfg.get("sim_rate_hz", SIM_RATE_HZ)),
        substeps=int(env_cfg.get("substeps", SUBSTEPS)),
        episode_length_s=float(env_cfg.get("episode_length_s", EPISODE_LENGTH_S)),
        action_scale=float(env_cfg.get("action_scale", ACTION_SCALE)),
        action_clip=float(env_cfg.get("action_clip", ACTION_CLIP)),
        gap_action_scale=float(env_cfg.get("gap_action_scale", GAP_ACTION_SCALE)),
        setpoint_leash_m=float(env_cfg.get("setpoint_leash_m", SETPOINT_LEASH_M)),
        pre_grasp_gap_m=float(env_cfg.get("pre_grasp_gap_m", PRE_GRASP_GAP_M)),
        close_floor_gap_m=float(env_cfg.get("close_floor_gap_m", CLOSE_FLOOR_GAP_M)),
        obj_ang_frame=str(env_cfg.get("obj_ang_frame", "world")),  # type: ignore[arg-type]
        reward_gamma=float(env_cfg.get("reward_gamma", REWARD_GAMMA)),
        place_clearance_m=float(env_cfg.get("place_clearance_m", PLACE_CLEARANCE_M)),
        release_max_height_m=float(env_cfg.get("release_max_height_m", RELEASE_MAX_HEIGHT_M)),
        press_limit_m=float(env_cfg.get("press_limit_m", PRESS_LIMIT_M)),
        near_table_m=float(env_cfg.get("near_table_m", NEAR_TABLE_M)),
        max_near_table_descent_m_s=float(
            env_cfg.get("max_near_table_descent_m_s", MAX_NEAR_TABLE_DESCENT_M_S)
        ),
        table_overload_margin_n=float(
            env_cfg.get("table_overload_margin_n", TABLE_OVERLOAD_MARGIN_N)
        ),
        place_success_dist_m=float(env_cfg.get("place_success_dist_m", TARGET_TOL_M)),
        drag_limit_m=float(env_cfg.get("drag_limit_m", DRAG_LIMIT_M)),
        tilt_limit_deg=float(env_cfg.get("tilt_limit_deg", TILT_LIMIT_DEG)),
        success_hold_steps=int(env_cfg.get("success_hold_steps", SUCCESS_HOLD_STEPS)),
        object_mass_kg=float(
            env_cfg.get("obj_mass_kg", env_cfg.get("object_mass_kg", OBJECT_MASS_KG))
        ),
        g2_speed_percent=float(env_cfg.get("g2_speed_percent", G2_SPEED_PERCENT)),
        g2_force_percent=float(env_cfg.get("g2_force_percent", G2_FORCE_PERCENT)),
        seed=seed,
    )
