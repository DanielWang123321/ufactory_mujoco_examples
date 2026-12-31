# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, UFACTORY Inc.
"""Unit and physics tests for examples/rl/pick_place (Pick-Place v5)."""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("rsl_rl")
pytest.importorskip("stable_baselines3")

from ufactory_mujoco.compose import compose_spec

from examples.rl.core.batched_ik import BatchArmIK, BatchArmKinematics
from examples.rl.pick_place.env import MuJoCoPickPlaceEnv
from examples.rl.pick_place.evaluate import evaluate_env
from examples.rl.pick_place.evaluate import main as eval_main
from examples.rl.pick_place.train import main as train_main
from examples.rl.training.artifacts import load_checkpoint_manifest
from examples.rl.training.env_protocol import BatchedEnvProtocol, validate_batched_env
from examples.rl.training.pick_place_config import HOME_Q_XARM6


def _make_flange_model() -> mujoco.MjModel:
    spec = compose_spec(arm="xarm6", gripper="gripper_g2")
    for body in spec.bodies:
        if body.name == "link6":
            body.add_site(name="flange_site", pos=[0.0, 0.0, 0.0])
            break
    return spec.compile()


def test_batch_arm_kinematics_and_jacobian_match_mujoco() -> None:
    model = _make_flange_model()
    data = mujoco.MjData(model)
    kin = BatchArmKinematics(model, site_name="flange_site")
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "flange_site")
    rng = np.random.default_rng(123)
    qs = rng.uniform(kin.joint_lower * 0.4, kin.joint_upper * 0.4, size=(12, 6))
    pos, rot, J = kin.pose_and_jacobian(qs)
    for i in range(qs.shape[0]):
        data.qpos[kin.qpos_adrs] = qs[i]
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        jacp = np.zeros((3, model.nv))
        jacr = np.zeros((3, model.nv))
        mujoco.mj_jacSite(model, data, jacp, jacr, site_id)
        np.testing.assert_allclose(pos[i], data.site_xpos[site_id], atol=1e-11)
        np.testing.assert_allclose(rot[i], data.site_xmat[site_id].reshape(3, 3), atol=1e-11)
        np.testing.assert_allclose(J[i, :3, :], jacp[:, kin.dof_adrs], atol=1e-10)
        np.testing.assert_allclose(J[i, 3:, :], jacr[:, kin.dof_adrs], atol=1e-10)


def test_batch_arm_ik_accuracy_and_rejection() -> None:
    model = _make_flange_model()
    kin = BatchArmKinematics(model, site_name="flange_site")
    ik = BatchArmIK(kin)
    q_home = np.asarray(HOME_Q_XARM6, dtype=np.float64)[None, :]
    p0, _ = kin.pose(q_home)
    q_init = np.repeat(q_home, 4, axis=0)
    targets = np.repeat(p0, 4, axis=0)
    targets[0] += [0.02, -0.02, -0.01]
    targets[1] += [-0.015, 0.02, 0.01]
    targets[2] += [0.01, 0.01, -0.02]
    targets[3] = [2.5, 0.0, 0.5]  # Unreachable -> must reject.
    quat = np.array([0.0, 1.0, 0.0, 0.0])
    q_sol, reject = ik.solve(targets, quat, q_init)
    assert not np.any(reject[:3])
    assert bool(reject[3])
    pos_sol, _ = kin.pose(q_sol[:3])
    np.testing.assert_allclose(pos_sol, targets[:3], atol=1e-4)


def test_pick_place_env_contract_and_contact_sensors() -> None:
    env = MuJoCoPickPlaceEnv(num_envs=4, device="cpu", nthread=2, noslip_mode="primal")
    try:
        assert isinstance(env, BatchedEnvProtocol)
        validate_batched_env(env)
        obs, _ = env.reset()
        assert obs.shape == (4, 70)
        assert torch.isfinite(obs).all()
        # Verify link6 flange home & pad offset match genesis v5 (0.18330 m).
        assert env.pre_lift_flange_floor_z == pytest.approx(0.18330, abs=5e-4)
        # Step with zero action -> cube rests on table (~0.1668 N), robot has NO table contact.
        for _ in range(5):
            obs, rew, term, trunc, info = env.step(torch.zeros((4, 4)))
        assert obs.shape == (4, 70) and torch.isfinite(obs).all()
        assert torch.isfinite(rew).all()
        assert term.dtype == torch.bool and trunc.dtype == torch.bool
        assert float(env.table_force.mean()) == pytest.approx(0.017 * 9.81, abs=0.05)
        assert not bool(env.robot_table_contact.any())
        assert float(env.robot_table_force.max()) == pytest.approx(0.0, abs=1e-6)
    finally:
        env.close()


def test_pick_place_expert_physics_64_episodes() -> None:
    env = MuJoCoPickPlaceEnv(num_envs=32, device="cpu", nthread=16, noslip_mode="primal")
    try:
        summary, _rows = evaluate_env(env, None, episodes=64, seed=17000)
        assert summary["success_rate"] >= 0.90, f"expert failed: {summary}"
        assert summary["press_mm"]["max"] <= 1.0, f"press exceeded 1 mm: {summary['press_mm']}"
        assert summary["collision_failed"] == 0, f"unexpected robot-table collision: {summary}"
        assert (
            summary["drag_failed"] == 0 and summary["tilt_failed"] == 0 and summary["dropped"] == 0
        )
    finally:
        env.close()


@pytest.mark.parametrize("servo_lag", ["off", "delay_lpf", "mujoco_delay"])
def test_pick_place_servo_lag_modes(servo_lag: str) -> None:
    env = MuJoCoPickPlaceEnv(
        num_envs=4,
        device="cpu",
        nthread=2,
        noslip_mode="primal",
        servo_lag=None if servo_lag == "off" else servo_lag,
    )
    try:
        if servo_lag == "mujoco_delay":
            assert env.model.nhistory > 0
            # Gripper actuator must remain unlagged.
            assert float(env.model.actuator_delay[env.gripper_act_id]) == 0.0
        obs, _ = env.reset()
        assert obs.shape == (4, 70)
        for _ in range(3):
            obs, _, _, _, _ = env.step(torch.zeros((4, 4)))
        assert torch.isfinite(obs).all()
    finally:
        env.close()


def test_pick_place_c31_monitor_integration() -> None:
    env = MuJoCoPickPlaceEnv(
        num_envs=2,
        device="cpu",
        gravity_mode="subtick_ff",
        noslip_mode="primal",
        collision_sensitivity=3,
    )
    try:
        assert env.gravity_mode == "subtick_ff"
        env.reset()
        for _ in range(2):
            obs, _, _, _, _ = env.step(torch.zeros((2, 4)))
            assert torch.isfinite(obs).all()
        assert env.last_collision_result is not None
        assert env.collision_trigger_count.shape == (2,)
    finally:
        env.close()


def test_pick_place_train_and_eval_smoke_both_frameworks(tmp_path: Path) -> None:
    for fw in ("rsl_rl", "sb3"):
        run_dir = tmp_path / fw
        argv = [
            "--framework",
            fw,
            "-B",
            "8",
            "--num-steps-per-env",
            "8",
            "--max-iterations",
            "2",
            "--device",
            "cpu",
            "--nthread",
            "4",
            "--noslip-mode",
            "primal",
            "--eval-episodes",
            "4",
            "--eval-seed",
            "17000",
            "--log-dir",
            str(run_dir),
        ]
        if fw == "sb3":
            argv.append("--vec-normalize")
        assert train_main(argv) == 0
        ckpt = run_dir / ("model_1.pt" if fw == "rsl_rl" else "model_1.zip")
        assert ckpt.is_file()
        manifest = load_checkpoint_manifest(ckpt, verify_hashes=True)
        assert manifest.framework == fw
        if fw == "sb3":
            assert manifest.vec_normalize_file is not None
            assert (run_dir / manifest.vec_normalize_file).suffix == ".json"
        assert (
            eval_main(
                [
                    "--checkpoint",
                    str(ckpt),
                    "--episodes",
                    "4",
                    "-B",
                    "4",
                    "--seed",
                    "17000",
                    "--device",
                    "cpu",
                    "--max-press-mm",
                    "10.0",
                ]
            )
            == 0
        )


def test_r02_pick_place_action_penalty_sign_and_saturation() -> None:
    """R02: out-of-range actions MUST yield strictly lower reward and match Genesis _action_penalty formula."""
    env = MuJoCoPickPlaceEnv(num_envs=2, device="cpu", nthread=2, noslip_mode="primal")
    try:
        # Formula parity with ufactory_genesis Pick & Place:
        # 0.001 * sum(a_clip^2) + 0.05 * sum(clamp(a - a_clip, -5, 5)^2)
        for val in (0.5, 1.0, 2.0, 10.0):
            act = torch.tensor([[val] * 4], dtype=torch.float32)
            a_clip = min(max(val, -1.0), 1.0)
            excess = min(max(val - a_clip, -5.0), 5.0)
            expected = 0.001 * 4.0 * (a_clip**2) + 0.05 * 4.0 * (excess**2)
            assert float(env._action_penalty(act)[0]) == pytest.approx(expected, abs=1e-6)

        env.set_evaluation_spawns(np.array([[0.4, 0.0], [0.4, 0.0]], dtype=np.float32))
        actions = torch.tensor([[1.0] * 4, [2.0] * 4], dtype=torch.float32)
        obs, rew, _, _, _ = env.step(actions)
        # Same clipped actions -> identical next obs, while action=2 pays 0.05 * 4 * (1^2) = 0.2 more penalty.
        np.testing.assert_allclose(obs[0].numpy(), obs[1].numpy(), atol=1e-6)
        assert float(rew[1] - rew[0]) == pytest.approx(-0.2, abs=1e-4)
        # Very large out-of-range actions clamp excess at +/-5 -> extra penalty saturates at 0.05 * 4 * 25 = 5.0.
        pen_sat = env._action_penalty(torch.tensor([[10.0] * 4], dtype=torch.float32))
        assert float(pen_sat[0]) == pytest.approx(0.001 * 4.0 + 0.05 * 4.0 * 25.0, abs=1e-6)
    finally:
        env.close()


def test_r07_r08_pick_place_custom_config_and_config_hash(tmp_path: Path) -> None:
    """R07/R08: custom action_scale, gap_action_scale, episode_length_s, and hidden_dims flow into train & eval."""
    import yaml

    from examples.rl.training.artifacts import ArtifactError

    train_config = yaml.safe_load(
        (
            Path(__file__).resolve().parents[2] / "examples/rl/pick_place/train_config.yaml"
        ).read_text()
    )
    train_config["environment"]["action_scale"] = 0.009
    train_config["environment"]["gap_action_scale"] = 0.006
    train_config["environment"]["episode_length_s"] = 4.0
    train_config["environment"]["press_limit_m"] = 0.002
    train_config["train"]["actor"]["hidden_dims"] = [64, 64]
    train_config["train"]["critic"]["hidden_dims"] = [64, 64]
    cfg_path = tmp_path / "custom_pp.yaml"
    cfg_path.write_text(yaml.safe_dump(train_config, sort_keys=False), encoding="utf-8")

    run_dir = tmp_path / "pp_custom"
    assert (
        train_main(
            [
                "--config",
                str(cfg_path),
                "--framework",
                "rsl_rl",
                "-B",
                "4",
                "--num-steps-per-env",
                "4",
                "--max-iterations",
                "1",
                "--device",
                "cpu",
                "--nthread",
                "2",
                "--noslip-mode",
                "primal",
                "--eval-episodes",
                "4",
                "--eval-seed",
                "17000",
                "--log-dir",
                str(run_dir),
            ]
        )
        == 0
    )
    saved = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    assert saved["env"]["action_scale"] == pytest.approx(0.009)
    assert saved["env"]["gap_action_scale"] == pytest.approx(0.006)
    assert saved["env"]["episode_length_s"] == pytest.approx(4.0)
    assert saved["env"]["press_limit_m"] == pytest.approx(0.002)
    assert saved["train"]["actor"]["hidden_dims"] == [64, 64]
    ckpt = run_dir / "model_0.pt"
    assert (
        eval_main(
            [
                "--checkpoint",
                str(ckpt),
                "--episodes",
                "4",
                "-B",
                "4",
                "--device",
                "cpu",
                "--max-press-mm",
                "10.0",
            ]
        )
        == 0
    )

    saved["env"]["action_scale"] = 0.5
    (run_dir / "config.yaml").write_text(yaml.safe_dump(saved, sort_keys=False), encoding="utf-8")
    with pytest.raises(ArtifactError, match="config SHA-256 mismatch"):
        eval_main(
            [
                "--checkpoint",
                str(ckpt),
                "--episodes",
                "4",
                "-B",
                "4",
                "--device",
                "cpu",
                "--max-press-mm",
                "10.0",
            ]
        )


def test_a08_a11_pick_place_config_precedence_and_eval_budget(tmp_path: Path) -> None:
    """A08 & A11: CLI --servo-lag off overrides config and eval budget metrics are recorded."""
    import json

    import yaml

    from examples.rl.pick_place.evaluate import main as eval_main
    from examples.rl.pick_place.train import DEFAULT_CONFIG
    from examples.rl.pick_place.train import main as train_main

    train_config = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    train_config["environment"]["gravity_mode"] = "subtick_ff"
    train_config["environment"]["collision_sensitivity"] = 3
    train_config["environment"]["nthread"] = 1
    train_config["environment"]["servo_lag"] = "delay_lpf"
    train_config["environment"]["noslip_mode"] = "off"
    train_config["train"]["actor"]["hidden_dims"] = [32, 32]
    train_config["train"]["critic"]["hidden_dims"] = [32, 32]
    custom_config = tmp_path / "custom_pp.yaml"
    custom_config.write_text(yaml.safe_dump(train_config, sort_keys=False), encoding="utf-8")

    run_dir = tmp_path / "pp_run"
    assert (
        train_main(
            [
                "--config",
                str(custom_config),
                "--framework",
                "rsl_rl",
                "-B",
                "2",
                "--num-steps-per-env",
                "4",
                "--max-iterations",
                "1",
                "--device",
                "cpu",
                "--servo-lag",
                "off",
                "--eval-episodes",
                "2",
                "--log-dir",
                str(run_dir),
            ]
        )
        == 0
    )
    saved = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert saved["env"]["gravity_mode"] == "subtick_ff"
    assert saved["env"]["collision_sensitivity"] == 3
    assert saved["env"]["nthread"] == 1
    assert saved["env"]["noslip_mode"] == "off"
    assert saved["env"]["servo_lag"]["mode"] == "off"
    assert saved["env"]["obj_ang_frame"] == "world"
    assert summary["noslip_mode"] == "off"
    assert summary["servo_lag"] == "off"
    assert summary["collision_sensitivity"] == 3
    assert summary["nthread"] == 1
    assert summary["eval_budget"]["scored_episodes"] == 2
    assert summary["eval_budget"]["total_env_steps"] > 0
    assert "eval_build_s" in summary["timings_s"] and "eval_rollout_s" in summary["timings_s"]
    assert (
        eval_main(
            [
                "--checkpoint",
                str(run_dir / "model_0.pt"),
                "--episodes",
                "2",
                "-B",
                "2",
                "--device",
                "cpu",
                "--max-press-mm",
                "10.0",
            ]
        )
        == 0
    )


def test_a14_a15_a19_pick_place_world_ang_vel_bool_mask_and_subtick_live_gap() -> None:
    """A14, A15, A19 & Boundary 2: world-frame obj_ang, 1-D bool mask reset, live subtick gap & C31 reset."""
    import math

    import mujoco

    env = MuJoCoPickPlaceEnv(
        num_envs=3,
        device="cpu",
        nthread=1,
        noslip_mode="off",
        gravity_mode="subtick_ff",
        collision_sensitivity=3,
        seed=7,
    )
    try:
        # A14: rotate cube 90 deg about X, Y, Z and compare get_obj_vel_ang() to mj_objectVelocity(flg_local=0).
        cube_body = int(mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "cube"))
        half = math.pi / 4.0
        quats = [
            [math.cos(half), math.sin(half), 0.0, 0.0],
            [math.cos(half), 0.0, math.sin(half), 0.0],
            [math.cos(half), 0.0, 0.0, math.sin(half)],
        ]
        ang_local = np.array([1.0, -0.4, 0.7], dtype=np.float64)
        for i, q_wxyz in enumerate(quats):
            env._qpos_view()[i, env.cube_qpos_adr + 3 : env.cube_qpos_adr + 7] = q_wxyz
            env._qvel_view()[i, env.cube_qvel_adr + 3 : env.cube_qvel_adr + 6] = ang_local
        _, ang_env = env.get_obj_vel_ang()
        obs = env.get_observations()
        for i in range(3):
            d_ref = mujoco.MjData(env.model)
            d_ref.qpos[:] = env._qpos_view()[i]
            d_ref.qvel[:] = env._qvel_view()[i]
            mujoco.mj_forward(env.model, d_ref)
            vel6 = np.zeros(6, dtype=np.float64)
            mujoco.mj_objectVelocity(env.model, d_ref, mujoco.mjtObj.mjOBJ_BODY, cube_body, vel6, 0)
            np.testing.assert_allclose(ang_env[i].cpu().numpy(), vel6[:3], atol=1e-5)
            np.testing.assert_allclose(obs[i, 28:31].cpu().numpy(), vel6[:3] / 2.0, atol=1e-5)

        # A15: 1-D bool mask resets only selected env; float indices rejected.
        env.episode_length_buf[:] = torch.tensor([6, 7, 8], dtype=torch.long)
        env.reset_idx(np.array([False, False, True], dtype=bool))
        assert env.episode_length_buf.tolist() == [6, 7, 0]
        with pytest.raises(TypeError, match="integer indices or 1-D boolean mask"):
            env.reset_idx(np.array([0.0, 1.0], dtype=np.float64))

        # Boundary 2: subtick_ff feeds live per-tick measured gap to G2Controller & full reset clears last C31 result.
        seen_gaps: list[float] = []
        orig_update = env.g2_controller.update

        def _spy_g2(q_drv, v_drv, dt, *, measured_gap_mm=None):
            seen_gaps.append(float(measured_gap_mm[0]))
            return orig_update(q_drv, v_drv, dt, measured_gap_mm=measured_gap_mm)

        env.g2_controller.update = _spy_g2  # type: ignore[method-assign]
        act = torch.zeros((3, env.num_actions), dtype=torch.float32)
        act[:, 3] = -1.0
        env.step(act)
        assert len(seen_gaps) == env.n_phys_steps
        assert seen_gaps[-1] < seen_gaps[0]
        assert env.last_collision_result is not None
        env.reset()
        assert env.last_collision_result is None
    finally:
        env.close()
