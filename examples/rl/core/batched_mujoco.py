# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, UFACTORY Inc.
"""High-throughput batched MuJoCo arm engine backed by ``mujoco.rollout.Rollout``.

Supports:
- Two gravity-compensation paths:
  * ``"gravcomp"`` (default): sets ``body.gravcomp = 1.0`` on arm bodies at compile time
    so all ``n_phys`` substeps execute inside the C++ ``Rollout`` worker pool in one call.
  * ``"subtick_ff"``: writes exact per-substep ``qfrc_bias`` feedforward (matching
    ``SimRobot._step``) and enables C31 ``BatchedCurrentCollisionDetector`` monitoring.
- Three servo lag modes via :mod:`ufactory_mujoco.servo_lag`:
  * ``"off"`` (default, zero overhead)
  * ``"delay_lpf"`` (ring-buffer pure delay + 1st-order LPF + optional PD velocity lead)
  * ``"mujoco_delay"`` (native MuJoCo ``actuator.delay`` / ``nsample`` / ``interp``)
- Exact vectorized forward kinematics (NumPy, matches ``mj_kinematics`` to <1e-12 m)
  so end-effector positions match ``qpos`` at the end of the final substep without
  the 1-substep lag of ``rollout(..., sensordata=...)``.
"""

from __future__ import annotations

import os
from typing import Any, Literal

import mujoco
import numpy as np
from mujoco import rollout
from numpy.typing import NDArray


def normalize_env_indices(envs_idx: Any, num_envs: int) -> NDArray[np.intp]:
    """Normalize environment indices or a 1-D boolean mask into validated integer indices.

    Accepts a 1-D boolean mask of length ``num_envs`` or a 1-D integer index array/sequence.
    Rejects floating-point/complex inputs, multi-dimensional arrays, wrong mask lengths, and
    out-of-range indices.
    """
    if hasattr(envs_idx, "detach") and hasattr(envs_idx, "cpu"):
        arr = envs_idx.detach().cpu().numpy()
    else:
        arr = np.asarray(envs_idx)
    if arr.size == 0:
        if arr.ndim > 1:
            raise ValueError(f"envs_idx must be 1-D, got shape {arr.shape}")
        if arr.dtype == np.bool_ and arr.shape != (num_envs,):
            raise ValueError(
                f"boolean envs_idx mask must have shape ({num_envs},), got {arr.shape}"
            )
        if np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.complexfloating):
            raise TypeError(
                f"envs_idx must be integer indices or 1-D boolean mask, got dtype {arr.dtype}"
            )
        return np.empty(0, dtype=np.intp)
    if arr.ndim != 1:
        raise ValueError(f"envs_idx must be 1-D, got shape {arr.shape}")
    if arr.dtype == np.bool_:
        if arr.shape != (num_envs,):
            raise ValueError(
                f"boolean envs_idx mask must have shape ({num_envs},), got {arr.shape}"
            )
        return np.flatnonzero(arr).astype(np.intp, copy=False)
    if np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.complexfloating):
        raise TypeError(
            f"envs_idx must be integer indices or 1-D boolean mask, got dtype {arr.dtype}"
        )
    if not np.issubdtype(arr.dtype, np.integer):
        raise TypeError(
            f"envs_idx must be integer indices or 1-D boolean mask, got dtype {arr.dtype}"
        )
    idx = arr.astype(np.intp, copy=False)
    if np.any((idx < 0) | (idx >= num_envs)):
        raise IndexError(
            f"envs_idx contains out-of-range index for num_envs={num_envs}: {idx.tolist()}"
        )
    return idx


from ufactory_mujoco.collision_detection import (
    BatchedCollisionCheckResult,
    BatchedCurrentCollisionDetector,
)
from ufactory_mujoco.compose import compose_spec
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

FloatArray = NDArray[np.float64]
GravityMode = Literal["gravcomp", "subtick_ff", "none"]
GRAVITY_MODES: tuple[GravityMode, ...] = ("gravcomp", "subtick_ff", "none")


def _quat_to_mat(q: NDArray[np.float64]) -> NDArray[np.float64]:
    w, x, y, z = q[0], q[1], q[2], q[3]
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _rodrigues_batch(axes: FloatArray, angles: FloatArray) -> FloatArray:
    """Batch Rodrigues rotation matrices for unit axis ``(3,)`` and angles ``(B,)``."""
    ax, ay, az = axes[0], axes[1], axes[2]
    c = np.cos(angles)
    s = np.sin(angles)
    omc = 1.0 - c
    R = np.empty((angles.shape[0], 3, 3), dtype=np.float64)
    R[:, 0, 0] = c + ax * ax * omc
    R[:, 0, 1] = ax * ay * omc - az * s
    R[:, 0, 2] = ax * az * omc + ay * s
    R[:, 1, 0] = ay * ax * omc + az * s
    R[:, 1, 1] = c + ay * ay * omc
    R[:, 1, 2] = ay * az * omc - ax * s
    R[:, 2, 0] = az * ax * omc - ay * s
    R[:, 2, 1] = az * ay * omc + ax * s
    R[:, 2, 2] = c + az * az * omc
    return R


class BatchKinematicsChain:
    """Exact vectorized forward kinematics from world to a target site on an arm chain."""

    def __init__(self, model: mujoco.MjModel, site_name: str = "attachment_site") -> None:
        site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_name)
        if site_id < 0:
            raise ValueError(f"site {site_name!r} not found in model")
        body_id = int(model.site_bodyid[site_id])
        chain: list[int] = []
        while body_id > 0:
            chain.append(body_id)
            body_id = int(model.body_parentid[body_id])
        chain.reverse()

        self._body_pos: list[FloatArray] = []
        self._body_mat: list[FloatArray] = []
        self._joints: list[
            list[tuple[int, int, FloatArray, FloatArray]]
        ] = []  # (type, qpos_adr, pos, axis)
        for bid in chain:
            self._body_pos.append(model.body_pos[bid].astype(np.float64).copy())
            self._body_mat.append(_quat_to_mat(model.body_quat[bid].astype(np.float64)))
            jadr = int(model.body_jntadr[bid])
            jnum = int(model.body_jntnum[bid])
            body_joints: list[tuple[int, int, FloatArray, FloatArray]] = []
            for j in range(jadr, jadr + jnum):
                jtype = int(model.jnt_type[j])
                if jtype not in (
                    int(mujoco.mjtJoint.mjJNT_HINGE),
                    int(mujoco.mjtJoint.mjJNT_SLIDE),
                ):
                    raise ValueError(f"unsupported joint type {jtype} on FK chain body {bid}")
                axis = model.jnt_axis[j].astype(np.float64).copy()
                norm = float(np.linalg.norm(axis))
                if norm > 0.0:
                    axis /= norm
                body_joints.append(
                    (
                        jtype,
                        int(model.jnt_qposadr[j]),
                        model.jnt_pos[j].astype(np.float64).copy(),
                        axis,
                    )
                )
            self._joints.append(body_joints)
        self._site_pos = model.site_pos[site_id].astype(np.float64).copy()

    def site_positions(self, qpos: FloatArray) -> FloatArray:
        """Compute world-frame ``(B, 3)`` site positions for ``qpos (B, nq)``."""
        B = qpos.shape[0]
        p = np.zeros((B, 3), dtype=np.float64)
        R = np.broadcast_to(np.eye(3, dtype=np.float64)[None, :, :], (B, 3, 3)).copy()
        for bpos, bmat, joints in zip(self._body_pos, self._body_mat, self._joints, strict=True):
            p = p + R @ bpos
            R = R @ bmat
            for jtype, qadr, jpos, axis in joints:
                q = qpos[:, qadr]
                if jtype == int(mujoco.mjtJoint.mjJNT_HINGE):
                    if np.any(jpos != 0.0):
                        p_pivot = p + R @ jpos
                        Rj = _rodrigues_batch(axis, q)
                        R = R @ Rj
                        p = p_pivot - R @ jpos
                    else:
                        R = R @ _rodrigues_batch(axis, q)
                else:
                    p = p + np.einsum("bij,bj->bi", R, axis[None, :] * q[:, None])
        return p + R @ self._site_pos


class BatchedArmSimulator:
    """Vectorized CPU arm simulator using ``mujoco.rollout.Rollout``."""

    def __init__(
        self,
        robot: str,
        *,
        num_envs: int,
        sim_dt: float = 0.004,
        servo_dt: float | None = None,
        nthread: int | None = None,
        gravity_mode: GravityMode = "gravcomp",
        joint_dynamics: JointDynamicsSelection | None = DEFAULT_JOINT_DYNAMICS,
        servo_lag: ServoLagConfig | str | None = None,
        collision_sensitivity: int = 0,
        site_name: str = "attachment_site",
    ) -> None:
        if num_envs < 1:
            raise ValueError(f"num_envs must be positive, got {num_envs}")
        if gravity_mode not in GRAVITY_MODES:
            raise ValueError(
                f"unsupported gravity_mode {gravity_mode!r}; expected one of {GRAVITY_MODES}"
            )
        if collision_sensitivity < 0 or collision_sensitivity > 5:
            raise ValueError(
                f"collision_sensitivity must be in [0, 5], got {collision_sensitivity}"
            )
        self.requested_gravity_mode: GravityMode = gravity_mode
        if collision_sensitivity > 0 and gravity_mode == "none":
            raise ValueError("collision_sensitivity > 0 is not supported with gravity_mode='none'")
        if collision_sensitivity > 0 and gravity_mode == "gravcomp":
            # Force subtick_ff so we capture exact step snapshots & run mj_inverse cleanly.
            gravity_mode = "subtick_ff"

        self.robot = str(robot).strip().lower().removesuffix("_1305")
        self.num_envs = int(num_envs)
        self.sim_dt = float(sim_dt)
        self.servo_dt = float(sim_dt if servo_dt is None else servo_dt)
        if not np.isfinite(self.servo_dt) or self.servo_dt <= 0.0:
            raise ValueError(f"servo_dt must be finite and positive, got {servo_dt!r}")
        self.gravity_mode: GravityMode = gravity_mode
        self.collision_sensitivity = int(collision_sensitivity)
        default_threads = min(max(1, (os.cpu_count() or 1) // 2), self.num_envs, 20)
        self.nthread = int(
            default_threads if nthread is None else max(1, min(int(nthread), self.num_envs))
        )

        spec = compose_spec(self.robot)
        spec.option.timestep = self.sim_dt
        if self.gravity_mode == "gravcomp":
            for body in spec.bodies:
                if body.name != "world":
                    body.gravcomp = 1.0

        arm_act_names = [a.name for a in spec.actuators]
        lag_pre: ServoLagConfig | None = None
        if servo_lag is not None:
            lag_pre = resolve_servo_lag_config(
                servo_lag, robot_key=self.robot, dof=len(arm_act_names)
            )
            if lag_pre.mode == "mujoco_delay":
                apply_mujoco_actuator_delay(spec, arm_act_names, lag_pre, dt_s=self.sim_dt)

        self.model = spec.compile()
        if joint_dynamics is not None:
            inject_joint_dynamics(self.model, joint_dynamics, robot=self.robot)

        self.dof = int(self.model.nu)
        self.nq = int(self.model.nq)
        self.nv = int(self.model.nv)
        self.arm_act_ids = np.arange(self.dof, dtype=np.intp)
        self.joint_lower = self.model.jnt_range[: self.dof, 0].astype(np.float64).copy()
        self.joint_upper = self.model.jnt_range[: self.dof, 1].astype(np.float64).copy()
        self.kp = self.model.actuator_gainprm[: self.dof, 0].astype(np.float64).copy()
        self.kv = (-self.model.actuator_biasprm[: self.dof, 2]).astype(np.float64).copy()
        self.pd_tau_s = extract_pd_tau_s(self.model, self.arm_act_ids.tolist())
        self.fk = BatchKinematicsChain(self.model, site_name=site_name)

        # Servo lag configuration (default off).
        if lag_pre is not None and lag_pre.enabled:
            self.servo_lag_config = resolve_servo_lag_config(
                lag_pre,
                robot_key=self.robot,
                dof=self.dof,
                pd_tau_s=self.pd_tau_s,
            )
            self.servo_lag_filter: ServoLagFilter | None = ServoLagFilter(
                self.servo_lag_config,
                dof=self.dof,
                num_envs=self.num_envs,
                dt_s=self.servo_dt,
            )
        else:
            self.servo_lag_config = ServoLagConfig(mode="off")
            self.servo_lag_filter = None

        # State layout for mujoco.rollout (mjSTATE_FULLPHYSICS includes mjSTATE_HISTORY).
        self._state_spec = int(mujoco.mjtState.mjSTATE_FULLPHYSICS)
        self._nstate = int(mujoco.mj_stateSize(self.model, self._state_spec))
        self._state = np.zeros((self.num_envs, self._nstate), dtype=np.float64)
        self._q_offset = 1  # time is at index 0 in FULLPHYSICS
        self._v_offset = 1 + self.nq

        self._pool: rollout.Rollout | None = None
        self._datas: list[mujoco.MjData] = []
        if self.gravity_mode != "subtick_ff":
            self._pool = rollout.Rollout(nthread=self.nthread)
            self._datas = [mujoco.MjData(self.model) for _ in range(self.nthread)]
            self._state_out_cache: dict[int, FloatArray] = {}
            self._ctrl_cache: dict[int, FloatArray] = {}
        else:
            self._datas = [mujoco.MjData(self.model) for _ in range(self.num_envs)]
            self._inv_model: mujoco.MjModel | None = None
            self._inv_data: mujoco.MjData | None = None
            self._collision_detector: BatchedCurrentCollisionDetector | None = None
            if self.collision_sensitivity > 0:
                inv_spec = compose_spec(self.robot)
                inv_spec.option.timestep = self.sim_dt
                inv_model = inv_spec.compile()
                if joint_dynamics is not None:
                    inject_joint_dynamics(inv_model, joint_dynamics, robot=self.robot)
                inv_model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
                inv_model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_LIMIT)
                inv_model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_EQUALITY)
                self._inv_model = inv_model
                self._inv_data = mujoco.MjData(inv_model)
                self._collision_detector = BatchedCurrentCollisionDetector(
                    self.num_envs,
                    self.robot,
                    self.dof,
                    sensitivity=self.collision_sensitivity,
                )
        self._last_collision_result: BatchedCollisionCheckResult | None = None
        self._collision_trigger_count = np.zeros(self.num_envs, dtype=np.int64)
        self._collision_active_steps = np.zeros(self.num_envs, dtype=np.int64)
        self._collision_active_duration_s = np.zeros(self.num_envs, dtype=np.float64)
        self._collision_prev_triggered = np.zeros(self.num_envs, dtype=bool)
        self._tmp_data = mujoco.MjData(self.model)
        self._has_history = int(getattr(self.model, "nhistory", 0)) > 0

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

    def reset(self, q0: FloatArray, envs_idx: Any = None) -> None:
        """Reset all or selected environments to joint positions ``q0`` at zero velocity."""
        if envs_idx is None:
            idx = np.arange(self.num_envs, dtype=np.intp)
        else:
            idx = normalize_env_indices(envs_idx, self.num_envs)
            if idx.size == 0:
                return
        q_arr = np.asarray(q0, dtype=np.float64)
        if q_arr.ndim == 1:
            q_mat = np.broadcast_to(q_arr[None, :], (idx.size, self.dof)).copy()
        else:
            q_mat = q_arr

        if self.servo_lag_filter is not None:
            self.servo_lag_filter.reset(envs_idx=None if envs_idx is None else idx, initial_q=q_mat)
        if self.gravity_mode == "subtick_ff" and self._collision_detector is not None:
            self._collision_detector.reset(env_ids=None if envs_idx is None else idx)
        self._collision_trigger_count[idx] = 0
        self._collision_active_steps[idx] = 0
        self._collision_active_duration_s[idx] = 0.0
        self._collision_prev_triggered[idx] = False
        if idx.size == self.num_envs:
            self._last_collision_result = None

        if self.gravity_mode == "subtick_ff":
            for pos, env_i in enumerate(idx.tolist()):
                d = self._datas[env_i]
                mujoco.mj_resetData(self.model, d)
                d.qpos[: self.dof] = q_mat[pos]
                d.ctrl[: self.dof] = q_mat[pos]
                if self._has_history:
                    seed_mujoco_actuator_history(
                        self.model, d, self.arm_act_ids.tolist(), q_mat[pos]
                    )
                mujoco.mj_forward(self.model, d)
                mujoco.mj_getState(self.model, d, self._state[env_i], self._state_spec)
        else:
            d = self._tmp_data
            if np.allclose(q_mat, q_mat[0]):
                mujoco.mj_resetData(self.model, d)
                d.qpos[: self.dof] = q_mat[0]
                d.ctrl[: self.dof] = q_mat[0]
                if self._has_history:
                    seed_mujoco_actuator_history(self.model, d, self.arm_act_ids.tolist(), q_mat[0])
                mujoco.mj_forward(self.model, d)
                row = np.empty(self._nstate, dtype=np.float64)
                mujoco.mj_getState(self.model, d, row, self._state_spec)
                self._state[idx] = row
            else:
                for pos, env_i in enumerate(idx.tolist()):
                    mujoco.mj_resetData(self.model, d)
                    d.qpos[: self.dof] = q_mat[pos]
                    d.ctrl[: self.dof] = q_mat[pos]
                    if self._has_history:
                        seed_mujoco_actuator_history(
                            self.model, d, self.arm_act_ids.tolist(), q_mat[pos]
                        )
                    mujoco.mj_forward(self.model, d)
                    mujoco.mj_getState(self.model, d, self._state[env_i], self._state_spec)

    def get_joint_positions(self) -> FloatArray:
        return self._state[:, self._q_offset : self._q_offset + self.dof].copy()

    def get_joint_velocities(self) -> FloatArray:
        return self._state[:, self._v_offset : self._v_offset + self.dof].copy()

    def get_ee_positions(self) -> FloatArray:
        return self.fk.site_positions(self._state[:, self._q_offset : self._q_offset + self.nq])

    def step_subticks(
        self,
        q_prev: FloatArray,
        q_target: FloatArray,
        *,
        n_phys: int | None = None,
        n_ticks: int | None = None,
        substeps: int = 1,
    ) -> None:
        """Advance ``n_ticks`` servo ticks (each with ``substeps`` physics solver steps).

        Servo target interpolation and optional ``servo_lag_filter`` run once per servo tick
        at ``self.servo_dt``, matching firmware/Genesis cadence even when ``substeps > 1``.
        Passing legacy ``n_phys`` without ``n_ticks`` advances ``n_phys`` ticks with ``substeps=1``.
        """
        sub = max(1, int(substeps))
        if n_ticks is not None:
            ticks = max(1, int(n_ticks))
        elif n_phys is not None:
            ticks = max(1, int(n_phys))
        else:
            ticks = 1
        steps = ticks * sub
        if self.gravity_mode == "subtick_ff":
            self._step_subticks_ff(q_prev, q_target, ticks=ticks, substeps=sub)
            return

        assert self._pool is not None
        ctrl = self._ctrl_cache.get(steps)
        if ctrl is None:
            ctrl = np.empty((self.num_envs, steps, self.dof), dtype=np.float64)
            self._ctrl_cache[steps] = ctrl
        state_out = self._state_out_cache.get(steps)
        if state_out is None:
            state_out = np.empty((self.num_envs, steps, self._nstate), dtype=np.float64)
            self._state_out_cache[steps] = state_out

        flt = self.servo_lag_filter
        for t in range(ticks):
            alpha = float(t + 1) / float(ticks)
            q_sub = q_prev + alpha * (q_target - q_prev)
            q_ctrl = flt.step(q_sub, dt_s=self.servo_dt).ctrl_q if flt is not None else q_sub
            ctrl[:, t * sub : (t + 1) * sub, :] = q_ctrl[:, None, :]

        self._pool.rollout(
            self.model,
            self._datas,
            self._state,
            ctrl,
            nstep=steps,
            state=state_out,
        )
        self._state[:] = state_out[:, -1, :]

    def _step_subticks_ff(
        self, q_prev: FloatArray, q_target: FloatArray, *, ticks: int, substeps: int = 1
    ) -> None:
        flt = self.servo_lag_filter
        det = self._collision_detector
        inv_m = self._inv_model
        inv_d = self._inv_data
        m = self.model
        dof = self.dof

        tau_real = np.empty((self.num_envs, dof), dtype=np.float64) if det is not None else None
        tau_theory = np.empty((self.num_envs, dof), dtype=np.float64) if det is not None else None
        qvel_fb = np.empty((self.num_envs, dof), dtype=np.float64) if det is not None else None

        for t in range(ticks):
            alpha = float(t + 1) / float(ticks)
            q_sub = q_prev + alpha * (q_target - q_prev)
            q_ctrl = flt.step(q_sub, dt_s=self.servo_dt).ctrl_q if flt is not None else q_sub

            for _sub in range(substeps):
                for i in range(self.num_envs):
                    d = self._datas[i]
                    d.ctrl[:dof] = q_ctrl[i]
                    mujoco.mj_step1(m, d)
                    tau_ff = d.qfrc_bias[:dof].copy()
                    d.qfrc_applied[:dof] = tau_ff
                    if det is not None:
                        q_pre = d.qpos[:dof].copy()
                        qd_pre = d.qvel[:dof].copy()
                    mujoco.mj_step2(m, d)
                    d.qfrc_applied[:dof] = 0.0
                    if det is not None and inv_m is not None and inv_d is not None:
                        assert (
                            tau_real is not None and tau_theory is not None and qvel_fb is not None
                        )
                        tau_real[i] = tau_ff + d.actuator_force[:dof]
                        # R05: evaluate C31 speed gate using post-step velocity to match ArmCollisionMonitor.
                        qvel_fb[i] = d.qvel[:dof]
                        inv_d.qpos[:dof] = q_pre
                        inv_d.qvel[:dof] = qd_pre
                        inv_d.qacc[:dof] = d.qacc[:dof]
                        mujoco.mj_inverse(inv_m, inv_d)
                        tau_theory[i] = inv_d.qfrc_inverse[:dof]
                if det is not None:
                    assert tau_real is not None and tau_theory is not None and qvel_fb is not None
                    res = det.update(
                        tau_theory,
                        qd_rad_s=qvel_fb,
                        dt_s=self.sim_dt,
                        tau_measured_nm=tau_real,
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

    def state_dict(self) -> dict[str, Any]:
        return {
            "state": self._state.copy(),
            "servo_lag": None
            if self.servo_lag_filter is None
            else self.servo_lag_filter.state_dict(),
            "collision_trigger_count": self._collision_trigger_count.copy(),
            "collision_active_steps": self._collision_active_steps.copy(),
            "collision_active_duration_s": self._collision_active_duration_s.copy(),
            "collision_prev_triggered": self._collision_prev_triggered.copy(),
            "collision_detector": (
                None
                if self.gravity_mode != "subtick_ff" or self._collision_detector is None
                else self._collision_detector.state_dict()
            ),
        }

    def load_state_dict(self, payload: dict[str, Any]) -> None:
        self._state[:] = np.asarray(payload["state"], dtype=np.float64)
        if self.servo_lag_filter is not None and payload.get("servo_lag") is not None:
            self.servo_lag_filter.load_state_dict(payload["servo_lag"])
        if "collision_trigger_count" in payload:
            self._collision_trigger_count[:] = np.asarray(
                payload["collision_trigger_count"], dtype=np.int64
            )
        if "collision_active_steps" in payload:
            self._collision_active_steps[:] = np.asarray(
                payload["collision_active_steps"], dtype=np.int64
            )
        else:
            self._collision_active_steps[:] = 0
        if "collision_active_duration_s" in payload:
            self._collision_active_duration_s[:] = np.asarray(
                payload["collision_active_duration_s"], dtype=np.float64
            )
        else:
            self._collision_active_duration_s[:] = 0.0
        if "collision_prev_triggered" in payload:
            self._collision_prev_triggered[:] = np.asarray(
                payload["collision_prev_triggered"], dtype=bool
            )
        else:
            self._collision_prev_triggered[:] = False
        if self.gravity_mode == "subtick_ff" and self._collision_detector is not None:
            if payload.get("collision_detector") is not None:
                self._collision_detector.load_state_dict(payload["collision_detector"])
            self._last_collision_result = None
        if self.gravity_mode == "subtick_ff":
            for i in range(self.num_envs):
                mujoco.mj_setState(self.model, self._datas[i], self._state[i], self._state_spec)
                mujoco.mj_forward(self.model, self._datas[i])

    def close(self) -> None:
        if self._pool is not None:
            self._pool.close()
            self._pool = None
