# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, UFACTORY Inc.
"""Vectorized forward kinematics, analytic geometric Jacobian, and damped least-squares IK."""

from __future__ import annotations

import mujoco
import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


def _quat_wxyz_to_mat(q: FloatArray) -> FloatArray:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _rodrigues_batch(axis: FloatArray, angles: FloatArray) -> FloatArray:
    ax, ay, az = float(axis[0]), float(axis[1]), float(axis[2])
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


def _rotation_error_vec_batch(R_cur: FloatArray, R_tgt: FloatArray) -> FloatArray:
    """World-frame SO(3) log error vector ``rotvec(R_tgt @ R_cur.T)`` of shape ``(B, 3)``."""
    R_err = np.einsum("bij,bkj->bik", R_tgt, R_cur)
    trace = R_err[:, 0, 0] + R_err[:, 1, 1] + R_err[:, 2, 2]
    cos_theta = np.clip(0.5 * (trace - 1.0), -1.0, 1.0)
    theta = np.arccos(cos_theta)
    skew = np.stack(
        [
            R_err[:, 2, 1] - R_err[:, 1, 2],
            R_err[:, 0, 2] - R_err[:, 2, 0],
            R_err[:, 1, 0] - R_err[:, 0, 1],
        ],
        axis=-1,
    )
    sin_theta = np.sin(theta)
    # Near zero: rotvec ≈ 0.5 * skew
    small = theta < 1e-6
    # Near pi: extract axis from symmetric part 0.5 * (R + R^T) + I
    near_pi = (np.pi - theta) < 1e-4

    safe_sin = np.where(np.abs(sin_theta) > 1e-9, sin_theta, 1.0)
    scale = np.where(small, 0.5, np.where(np.abs(sin_theta) > 1e-9, theta / (2.0 * safe_sin), 0.5))
    out = skew * scale[:, None]

    if np.any(near_pi):
        idx = np.flatnonzero(near_pi)
        for i in idx.tolist():
            diag = np.maximum(0.0, 0.5 * (np.diag(R_err[i]) + 1.0))
            k = int(np.argmax(diag))
            axis = np.zeros(3, dtype=np.float64)
            col = 0.5 * (R_err[i, :, k] + R_err[i, k, :])
            col[k] += 1.0
            norm = float(np.linalg.norm(col))
            if norm > 1e-12:
                axis = col / norm
            else:
                axis[k] = 1.0
            out[i] = axis * float(theta[i])
    return out


class BatchArmKinematics:
    """Vectorized FK, orientation, and 6xD geometric Jacobian for a serial arm site."""

    def __init__(self, model: mujoco.MjModel, site_name: str = "flange_site") -> None:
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
        self._body_joints: list[list[tuple[int, int, int, FloatArray, FloatArray]]] = []
        jnt_local_idx = 0
        qpos_adrs: list[int] = []
        dof_adrs: list[int] = []
        q_lo: list[float] = []
        q_hi: list[float] = []

        for bid in chain:
            self._body_pos.append(model.body_pos[bid].astype(np.float64).copy())
            self._body_mat.append(_quat_wxyz_to_mat(model.body_quat[bid].astype(np.float64)))
            jadr = int(model.body_jntadr[bid])
            jnum = int(model.body_jntnum[bid])
            entries: list[tuple[int, int, int, FloatArray, FloatArray]] = []
            for j in range(jadr, jadr + jnum):
                jtype = int(model.jnt_type[j])
                if jtype != int(mujoco.mjtJoint.mjJNT_HINGE):
                    raise ValueError(
                        f"BatchArmKinematics requires hinge joints on chain, got type {jtype}"
                    )
                axis = model.jnt_axis[j].astype(np.float64).copy()
                norm = float(np.linalg.norm(axis))
                if norm > 0.0:
                    axis /= norm
                qa = int(model.jnt_qposadr[j])
                da = int(model.jnt_dofadr[j])
                entries.append(
                    (jnt_local_idx, qa, da, model.jnt_pos[j].astype(np.float64).copy(), axis)
                )
                qpos_adrs.append(qa)
                dof_adrs.append(da)
                if int(model.jnt_limited[j]) != 0:
                    q_lo.append(float(model.jnt_range[j, 0]))
                    q_hi.append(float(model.jnt_range[j, 1]))
                else:
                    q_lo.append(-np.inf)
                    q_hi.append(np.inf)
                jnt_local_idx += 1
            self._body_joints.append(entries)

        self.dof = jnt_local_idx
        self.qpos_adrs = np.asarray(qpos_adrs, dtype=np.intp)
        self.dof_adrs = np.asarray(dof_adrs, dtype=np.intp)
        self.joint_lower = np.asarray(q_lo, dtype=np.float64)
        self.joint_upper = np.asarray(q_hi, dtype=np.float64)
        self._site_pos = model.site_pos[site_id].astype(np.float64).copy()
        self._site_mat = _quat_wxyz_to_mat(model.site_quat[site_id].astype(np.float64))

    def pose_and_jacobian(self, q_arm: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Compute ``(pos (B, 3), rot (B, 3, 3), J (B, 6, dof))`` for arm joints ``q_arm (B, dof)``."""
        if q_arm.ndim != 2 or q_arm.shape[1] != self.dof:
            raise ValueError(f"q_arm must have shape (B, {self.dof}), got {q_arm.shape}")
        B = q_arm.shape[0]
        p = np.zeros((B, 3), dtype=np.float64)
        R = np.broadcast_to(np.eye(3, dtype=np.float64)[None, :, :], (B, 3, 3)).copy()
        origins = np.empty((B, self.dof, 3), dtype=np.float64)
        axes_w = np.empty((B, self.dof, 3), dtype=np.float64)

        for bpos, bmat, joints in zip(
            self._body_pos, self._body_mat, self._body_joints, strict=True
        ):
            p = p + np.einsum("bij,j->bi", R, bpos)
            R = R @ bmat
            for local_i, _qa, _da, jpos, axis in joints:
                o_w = p + np.einsum("bij,j->bi", R, jpos) if np.any(jpos != 0.0) else p
                z_w = np.einsum("bij,j->bi", R, axis)
                origins[:, local_i, :] = o_w
                axes_w[:, local_i, :] = z_w
                Rj = _rodrigues_batch(axis, q_arm[:, local_i])
                if np.any(jpos != 0.0):
                    R = R @ Rj
                    p = o_w - np.einsum("bij,j->bi", R, jpos)
                else:
                    R = R @ Rj

        p_site = p + np.einsum("bij,j->bi", R, self._site_pos)
        R_site = R @ self._site_mat
        r_vec = p_site[:, None, :] - origins  # (B, dof, 3)
        J_v = np.cross(axes_w, r_vec)  # (B, dof, 3)
        J = np.empty((B, 6, self.dof), dtype=np.float64)
        J[:, :3, :] = np.swapaxes(J_v, 1, 2)
        J[:, 3:, :] = np.swapaxes(axes_w, 1, 2)
        return p_site, R_site, J

    def pose(self, q_arm: FloatArray) -> tuple[FloatArray, FloatArray]:
        pos, rot, _ = self.pose_and_jacobian(q_arm)
        return pos, rot

    def linear_velocity(self, q_arm: FloatArray, qd_arm: FloatArray) -> FloatArray:
        _, _, J = self.pose_and_jacobian(q_arm)
        return np.einsum("bij,bj->bi", J[:, :3, :], qd_arm)


class BatchArmIK:
    """Vectorized damped least-squares 6-DOF IK aligned with Genesis Pick-Place v5 rejection rules."""

    def __init__(
        self,
        kinematics: BatchArmKinematics,
        *,
        damping: float = 0.01,
        max_iters: int = 16,
        pos_tol: float = 1e-4,
        rot_tol: float = 1e-3,
        max_joint_step: float = 0.5,
        reject_pos_err: float = 0.001,
        reject_rot_err: float = 0.01,
        reject_joint_jump: float = 0.5,
        limit_tol: float = 1e-5,
    ) -> None:
        self.kin = kinematics
        self.damping = float(damping)
        self.max_iters = int(max_iters)
        self.pos_tol = float(pos_tol)
        self.rot_tol = float(rot_tol)
        self.max_joint_step = float(max_joint_step)
        self.reject_pos_err = float(reject_pos_err)
        self.reject_rot_err = float(reject_rot_err)
        self.reject_joint_jump = float(reject_joint_jump)
        self.limit_tol = float(limit_tol)
        self._eye6 = np.eye(6, dtype=np.float64)[None, :, :]

    def solve(
        self,
        target_pos: FloatArray,
        target_quat_wxyz: FloatArray,
        q_init: FloatArray,
    ) -> tuple[FloatArray, NDArray[np.bool_]]:
        """Solve batched pose IK. Returns ``(q_sol (B, dof), reject (B,))``."""
        B = target_pos.shape[0]
        dof = self.kin.dof
        if target_pos.shape != (B, 3) or q_init.shape != (B, dof):
            raise ValueError("shape mismatch in BatchArmIK.solve")
        if target_quat_wxyz.ndim == 1:
            q_wxyz = np.broadcast_to(target_quat_wxyz[None, :], (B, 4))
        else:
            q_wxyz = target_quat_wxyz
        R_tgt = np.stack([_quat_wxyz_to_mat(q_wxyz[i]) for i in range(B)], axis=0)

        q = np.clip(
            q_init.astype(np.float64, copy=True), self.kin.joint_lower, self.kin.joint_upper
        )
        lam2 = self.damping * self.damping
        active = np.ones(B, dtype=bool)
        err6 = np.zeros((B, 6), dtype=np.float64)

        for _ in range(self.max_iters):
            idx = np.flatnonzero(active)
            if idx.size == 0:
                break
            pos, rot, J = self.kin.pose_and_jacobian(q[idx])
            e_pos = target_pos[idx] - pos
            e_rot = _rotation_error_vec_batch(rot, R_tgt[idx])
            p_norm = np.linalg.norm(e_pos, axis=-1)
            r_norm = np.linalg.norm(e_rot, axis=-1)
            err6[idx, :3] = e_pos
            err6[idx, 3:] = e_rot

            converged = (p_norm <= self.pos_tol) & (r_norm <= self.rot_tol)
            if np.any(converged):
                active[idx[converged]] = False
            sub = ~converged
            if not np.any(sub):
                break
            idx_s = idx[sub]
            J_s = J[sub]
            e_s = err6[idx_s]
            H = np.einsum("bij,bkj->bik", J_s, J_s) + lam2 * self._eye6
            y = np.linalg.solve(H, e_s[..., None])[..., 0]
            dq = np.einsum("bji,bj->bi", J_s, y)
            max_abs = np.max(np.abs(dq), axis=-1, keepdims=True)
            scale = np.where(
                max_abs > self.max_joint_step, self.max_joint_step / np.maximum(max_abs, 1e-12), 1.0
            )
            q[idx_s] = np.clip(q[idx_s] + dq * scale, self.kin.joint_lower, self.kin.joint_upper)

        pos_f, rot_f, _ = self.kin.pose_and_jacobian(q)
        e_pos_f = target_pos - pos_f
        e_rot_f = _rotation_error_vec_batch(rot_f, R_tgt)
        pos_err = np.linalg.norm(e_pos_f, axis=-1)
        rot_err = np.linalg.norm(e_rot_f, axis=-1)

        reject = (
            (~np.all(np.isfinite(q), axis=-1))
            | (~np.isfinite(pos_err))
            | (~np.isfinite(rot_err))
            | (np.max(np.abs(q - q_init), axis=-1) > self.reject_joint_jump)
            | np.any(q < self.kin.joint_lower[None, :] - self.limit_tol, axis=-1)
            | np.any(q > self.kin.joint_upper[None, :] + self.limit_tol, axis=-1)
            | (pos_err > self.reject_pos_err)
            | (rot_err > self.reject_rot_err)
        )
        return q, reject
