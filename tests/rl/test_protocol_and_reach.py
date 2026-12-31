# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, UFACTORY Inc.
"""Unit tests for examples/rl protocol, JSON VecNormalize, batched MuJoCo engine, and Reach v3."""

from __future__ import annotations

import json
from pathlib import Path

import mujoco
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("rsl_rl")
pytest.importorskip("stable_baselines3")
from stable_baselines3.common.vec_env import VecNormalize
from ufactory_mujoco.compose import load_model

from examples.rl.core.batched_mujoco import BatchKinematicsChain
from examples.rl.reach.env import MuJoCoReachEnv
from examples.rl.reach.evaluate import main as eval_main
from examples.rl.reach.train import main as train_main
from examples.rl.training.artifacts import ArtifactError, load_checkpoint_manifest
from examples.rl.training.env_protocol import (
    TERMINAL_OBS_ENV_IDS_KEY,
    TERMINAL_OBSERVATIONS_KEY,
    BatchedEnvProtocol,
    validate_batched_env,
)
from examples.rl.training.reach_config import REACH_RL_ROBOTS
from examples.rl.training.rsl_rl import RslRlVecEnvWrapper
from examples.rl.training.sb3 import (
    Sb3VecEnvWrapper,
    apply_vec_normalize_stats,
    load_vec_normalize_stats,
    normalize_obs_with_stats,
    save_vec_normalize_stats,
)


class _MockBatchedEnv:
    def __init__(self, num_envs: int = 4, num_obs: int = 6, num_actions: int = 2) -> None:
        self.num_envs = num_envs
        self.num_obs = num_obs
        self.num_actions = num_actions
        self.max_episode_length = 3
        self.episode_length_buf = torch.zeros(num_envs, dtype=torch.int32)
        self.device = torch.device("cpu")
        self.cfg: dict[str, object] = {"mock": True}
        self._obs = torch.zeros((num_envs, num_obs), dtype=torch.float32)

    def get_observations(self) -> torch.Tensor:
        return self._obs.clone()

    def reset(self) -> tuple[torch.Tensor, dict[str, object]]:
        self.episode_length_buf.zero_()
        self._obs.zero_()
        return self.get_observations(), {}

    def step(self, actions: torch.Tensor):
        self.episode_length_buf += 1
        self._obs[:, : self.num_actions] = actions
        rewards = torch.ones(self.num_envs, dtype=torch.float32)
        terminated = torch.zeros(self.num_envs, dtype=torch.bool)
        truncated = self.episode_length_buf >= self.max_episode_length
        terminated[0] = True
        done_ids = (terminated | truncated).nonzero(as_tuple=False).flatten()
        extras: dict[str, object] = {
            TERMINAL_OBSERVATIONS_KEY: self._obs[done_ids].clone(),
            TERMINAL_OBS_ENV_IDS_KEY: done_ids.clone(),
        }
        self._obs[done_ids] = 0.0
        self.episode_length_buf[done_ids] = 0
        return self.get_observations(), rewards, terminated, truncated, extras


def test_protocol_and_dual_adapters() -> None:
    env = _MockBatchedEnv()
    assert isinstance(env, BatchedEnvProtocol)
    validate_batched_env(env)

    rsl = RslRlVecEnvWrapper(env)
    td, _ = rsl.reset()
    assert "policy" in td and td["policy"].shape == (4, 6)
    td2, rew, dones, extras = rsl.step(torch.full((4, 2), 0.5))
    assert td2["policy"].shape == (4, 6)
    assert rew.shape == (4,) and bool(dones[0]) and "time_outs" in extras

    sb3 = Sb3VecEnvWrapper(env)
    obs = sb3.reset()
    assert obs.shape == (4, 6)
    sb3.step_async(np.full((4, 2), 0.25, dtype=np.float32))
    obs2, rew2, dones2, infos = sb3.step_wait()
    assert obs2.shape == (4, 6) and rew2.shape == (4,) and bool(dones2[0])
    assert "terminal_observation" in infos[0] and infos[0]["TimeLimit.truncated"] is False


def test_json_vec_normalize_roundtrip_and_rejection(tmp_path: Path) -> None:
    env = _MockBatchedEnv(num_envs=4, num_obs=6, num_actions=2)
    vec = VecNormalize(
        Sb3VecEnvWrapper(env), norm_obs=True, norm_reward=True, clip_obs=5.0, gamma=0.99
    )
    vec.reset()
    for val in (0.2, -0.4, 0.8, 1.5):
        vec.step_async(np.full((4, 2), val, dtype=np.float32))
        vec.step_wait()

    stats_path = tmp_path / "vec_normalize.json"
    save_vec_normalize_stats(vec, stats_path)
    raw_text = stats_path.read_text(encoding="utf-8")
    assert "pickle" not in raw_text.lower()
    stats = load_vec_normalize_stats(stats_path)

    fresh = VecNormalize(Sb3VecEnvWrapper(env), norm_obs=False, norm_reward=False)
    apply_vec_normalize_stats(fresh, stats)
    sample = np.linspace(-1.0, 1.0, 6, dtype=np.float32)
    np.testing.assert_allclose(
        normalize_obs_with_stats(sample, stats),
        normalize_obs_with_stats(sample, fresh),
        atol=1e-7,
    )

    bad = json.loads(raw_text)
    bad["obs_rms"]["var"][0] = -1.0
    bad_path = tmp_path / "bad.json"
    bad_path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ArtifactError):
        load_vec_normalize_stats(bad_path)

    nan_path = tmp_path / "nan.json"
    nan_path.write_text(raw_text.replace("5.0", "NaN", 1), encoding="utf-8")
    with pytest.raises(ArtifactError):
        load_vec_normalize_stats(nan_path)


@pytest.mark.parametrize("robot", REACH_RL_ROBOTS)
def test_batch_fk_matches_mujoco_all_arms(robot: str) -> None:
    model = load_model(robot, scene=False)
    data = mujoco.MjData(model)
    chain = BatchKinematicsChain(model, site_name="attachment_site")
    rng = np.random.default_rng(42)
    lo, hi = model.jnt_range[: model.nu, 0], model.jnt_range[: model.nu, 1]
    qs = rng.uniform(lo * 0.5, hi * 0.5, size=(16, model.nq))
    pred = chain.site_positions(qs)
    ref = np.empty_like(pred)
    for i in range(qs.shape[0]):
        data.qpos[:] = qs[i]
        mujoco.mj_kinematics(model, data)
        ref[i] = data.site_xpos[0]
    np.testing.assert_allclose(pred, ref, atol=1e-12)


@pytest.mark.parametrize("servo_lag", ["off", "delay_lpf", "mujoco_delay"])
def test_reach_env_contract_and_servo_lag_modes(servo_lag: str) -> None:
    env = MuJoCoReachEnv(
        "xarm6", num_envs=8, device="cpu", servo_lag=None if servo_lag == "off" else servo_lag
    )
    try:
        validate_batched_env(env)
        obs, _ = env.reset()
        assert obs.shape == (8, 24)  # 3 * 6 + 6
        obs2, rew, term, trunc, extras = env.step(torch.full((8, 6), 0.3))
        assert obs2.shape == (8, 24) and rew.shape == (8,)
        assert term.dtype == torch.bool and trunc.dtype == torch.bool
        assert isinstance(extras, dict)
    finally:
        env.close()


def test_reach_env_subtick_ff_with_c31_monitor() -> None:
    env = MuJoCoReachEnv(
        "xarm6",
        num_envs=4,
        device="cpu",
        gravity_mode="subtick_ff",
        servo_lag="delay_lpf",
        collision_sensitivity=3,
    )
    try:
        assert env.sim.gravity_mode == "subtick_ff"
        env.reset()
        for _ in range(3):
            env.step(torch.zeros((4, 6)))
        assert env.sim.last_collision_result is not None
        assert env.sim.collision_trigger_count.shape == (4,)
    finally:
        env.close()


def test_reach_train_and_eval_smoke_both_frameworks(tmp_path: Path) -> None:
    for fw in ("rsl_rl", "sb3"):
        run_dir = tmp_path / fw
        argv = [
            "--robot",
            "xarm6",
            "--framework",
            fw,
            "-B",
            "16",
            "--num-steps-per-env",
            "8",
            "--max-iterations",
            "2",
            "--device",
            "cpu",
            "--nthread",
            "4",
            "--eval-episodes",
            "8",
            "--eval-seeds",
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
        # Verify evaluation CLI reloads manifest-verified checkpoint cleanly.
        assert (
            eval_main(
                [
                    "--checkpoint",
                    str(ckpt),
                    "--episodes",
                    "8",
                    "--num-envs",
                    "8",
                    "--seed",
                    "17000",
                    "--device",
                    "cpu",
                ]
            )
            == 0
        )


def test_r01_reach_velocity_penalty_sign() -> None:
    """R01: Reach reward matches Genesis formula (exp(-10*d) and -sum(qd^2), scaled by ctrl_dt)."""
    env = MuJoCoReachEnv(
        "xarm6",
        num_envs=3,
        device="cpu",
        reward_cfg={"reach": 1.0, "action_penalty": 0.001, "success": 0.0},
    )
    try:
        env.reset()
        # Set targets far away so success never triggers.
        env.set_targets(np.full((3, 3), 2.0))
        env.sim._state[0, env.sim._v_offset : env.sim._v_offset + 6] = 0.0
        env.sim._state[1, env.sim._v_offset : env.sim._v_offset + 6] = 1.0
        env.sim._state[2, env.sim._v_offset : env.sim._v_offset + 6] = -1.0
        _, rew_lo, _, _, _ = env.step(torch.zeros((3, 6)))
        qd_lo = env.sim.get_joint_velocities()
        ee_lo = env.sim.get_ee_positions()
        dist_lo = np.linalg.norm(env.target_pos_np - ee_lo, axis=-1)
        expected_reach = np.exp(-10.0 * dist_lo) * env.ctrl_dt
        expected_pen = -0.001 * env.ctrl_dt * np.sum(qd_lo * qd_lo, axis=-1)
        np.testing.assert_allclose(rew_lo.numpy(), expected_reach + expected_pen, atol=1e-6)
        assert float(env.episode_sums["action_penalty"][0]) == pytest.approx(0.0, abs=1e-9)
        assert float(env.episode_sums["action_penalty"][1]) < 0.0
        assert float(env.episode_sums["action_penalty"][2]) < 0.0
        assert float(env.episode_sums["action_penalty"][1]) == pytest.approx(
            float(env.episode_sums["action_penalty"][2]), rel=0.02
        )

        env.sim._state[1, env.sim._v_offset : env.sim._v_offset + 6] = 2.0
        _, rew_hi, _, _, _ = env.step(torch.zeros((3, 6)))
        qd_hi = env.sim.get_joint_velocities()
        ee_hi = env.sim.get_ee_positions()
        dist_hi = np.linalg.norm(env.target_pos_np - ee_hi, axis=-1)
        expected_hi = (
            np.exp(-10.0 * dist_hi) - 0.001 * np.sum(qd_hi * qd_hi, axis=-1)
        ) * env.ctrl_dt
        np.testing.assert_allclose(rew_hi.numpy(), expected_hi, atol=1e-6)
        assert float(rew_hi[1]) < float(rew_lo[1])
    finally:
        env.close()


def test_r04_r05_r06_batched_c31_guards_post_step_vel_and_snapshot() -> None:
    """R04 rejects none+C31 & logs requested/effective mode; R05 matches post-step qvel gate; R06 snapshots credits."""
    from ufactory_mujoco.collision_monitor import ArmCollisionMonitorConfig
    from ufactory_mujoco.sim_robot import SimRobot

    from examples.rl.core.batched_mujoco import BatchedArmSimulator

    with pytest.raises(ValueError, match="gravity_mode='none'"):
        BatchedArmSimulator("xarm6", num_envs=2, gravity_mode="none", collision_sensitivity=3)

    sim = BatchedArmSimulator(
        "xarm6", num_envs=1, sim_dt=0.002, gravity_mode="gravcomp", collision_sensitivity=5
    )
    try:
        assert sim.requested_gravity_mode == "gravcomp"
        assert sim.gravity_mode == "subtick_ff"
        q0 = np.zeros(6)
        sim.reset(q0)
        # Apply 35 Nm disturbance on link1 around Z and compare trigger step against SimRobot ArmCollisionMonitor.
        cfg = ArmCollisionMonitorConfig(sensitivity=5, mode="record")
        with SimRobot(
            "xarm6", timestep=0.002, start=q0, collision_monitor_config=cfg, overload_mode="ignore"
        ) as arm:
            arm.data.xfrc_applied[arm.model.body("link1").id, 5] = 35.0
            sim._datas[0].xfrc_applied[sim.model.body("link1").id, 5] = 35.0
            snap_74 = None
            trig_step_mj = None
            trig_step_batch = None
            for step in range(1, 80):
                arm.step()
                sim.step_subticks(q0, q0, n_phys=1)
                if trig_step_mj is None and arm.collision_monitor.is_latched:
                    trig_step_mj = step
                if trig_step_batch is None and int(sim.collision_trigger_count[0]) > 0:
                    trig_step_batch = step
                if step == 74:
                    snap_74 = sim.state_dict()
            assert trig_step_mj is not None and trig_step_batch == trig_step_mj

            # R06: restoring step 74 snapshot must replay step 75 with identical credits and trigger state.
            assert snap_74 is not None
            sim.load_state_dict(snap_74)
            assert sim.last_collision_result is None
            sim._datas[0].xfrc_applied[sim.model.body("link1").id, 5] = 35.0
            sim.step_subticks(q0, q0, n_phys=1)
            assert sim.last_collision_result is not None
            if trig_step_batch is not None and trig_step_batch > 75:
                assert not bool(sim.last_collision_result.triggered[0])
            elif trig_step_batch == 75:
                assert bool(sim.last_collision_result.triggered[0])

            # R05 deceleration crossing 0.01 rad/s: pre-step |qd[0]| > 0.01, post-step |qd[0]| < 0.01.
            crossed = False
            for torque in (-0.5, -1.0, -2.0, -4.0, -8.0, -15.0):
                sim.reset(q0)
                sim._datas[0].qvel[0] = 0.02
                sim._datas[0].xfrc_applied[sim.model.body("link1").id, 5] = torque
                mujoco.mj_forward(sim.model, sim._datas[0])
                sim.step_subticks(q0, q0, n_phys=1)
                qd_post = float(sim._datas[0].qvel[0])
                if abs(qd_post) < 0.01:
                    with SimRobot(
                        "xarm6",
                        timestep=0.002,
                        start=q0,
                        collision_monitor_config=cfg,
                        overload_mode="ignore",
                    ) as arm2:
                        arm2.data.qvel[0] = 0.02
                        arm2.data.xfrc_applied[arm2.model.body("link1").id, 5] = torque
                        mujoco.mj_forward(arm2.model, arm2.data)
                        arm2.step()
                        crossed = True
                        assert sim.last_collision_result is not None
                        np.testing.assert_allclose(
                            sim.last_collision_result.credits[0],
                            arm2.collision_monitor.last_result.credits,
                            atol=1e-10,
                        )
                        assert float(sim.last_collision_result.credits[0, 0]) == pytest.approx(
                            0.0, abs=1e-12
                        )
                    break
            assert crossed, (
                "expected braking torque to decelerate |qd[0]| below 0.01 rad/s in one tick"
            )
    finally:
        sim.close()


def test_r07_r08_r09_config_hash_custom_config_and_vecnorm_validation(tmp_path: Path) -> None:
    """R07 verifies config hash; R08 threads custom config into train & eval; R09 rejects bad VecNormalize JSON."""
    import yaml

    # R08: non-default action_scale, episode_length_s, success_distance_m, and hidden_dims
    custom_config = yaml.safe_load(
        (Path(__file__).resolve().parents[2] / "examples/rl/reach/train_config.yaml").read_text()
    )
    custom_config["environment"]["action_scale"] = 0.08
    custom_config["environment"]["episode_length_s"] = 3.0
    custom_config["environment"]["success_distance_m"] = 0.015
    custom_config["train"]["actor"]["hidden_dims"] = [64, 32]
    custom_config["train"]["critic"]["hidden_dims"] = [64, 32]
    config_path = tmp_path / "custom_reach.yaml"
    config_path.write_text(yaml.safe_dump(custom_config, sort_keys=False), encoding="utf-8")

    run_dir = tmp_path / "rsl_custom"
    assert (
        train_main(
            [
                "--robot",
                "xarm6",
                "--config",
                str(config_path),
                "--framework",
                "rsl_rl",
                "-B",
                "8",
                "--num-steps-per-env",
                "4",
                "--max-iterations",
                "1",
                "--device",
                "cpu",
                "--nthread",
                "2",
                "--eval-episodes",
                "4",
                "--eval-seeds",
                "17000",
                "--log-dir",
                str(run_dir),
            ]
        )
        == 0
    )
    saved_cfg = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    assert saved_cfg["env"]["action_scale"] == pytest.approx(0.08)
    assert saved_cfg["env"]["episode_length_s"] == pytest.approx(3.0)
    assert saved_cfg["env"]["success_distance_m"] == pytest.approx(0.015)
    assert saved_cfg["train"]["actor"]["hidden_dims"] == [64, 32]
    ckpt = run_dir / "model_0.pt"
    assert (
        eval_main(
            ["--checkpoint", str(ckpt), "--episodes", "4", "--num-envs", "4", "--device", "cpu"]
        )
        == 0
    )

    # R07: tampering config.yaml must be rejected by evaluate.
    tampered = dict(saved_cfg)
    tampered["env"] = dict(saved_cfg["env"], action_scale=0.9)
    (run_dir / "config.yaml").write_text(
        yaml.safe_dump(tampered, sort_keys=False), encoding="utf-8"
    )
    with pytest.raises(ArtifactError, match="config SHA-256 mismatch"):
        eval_main(
            ["--checkpoint", str(ckpt), "--episodes", "4", "--num-envs", "4", "--device", "cpu"]
        )

    # R09: string "false" and 1-element broadcast statistics must be rejected.
    bad_bool = tmp_path / "bad_bool.json"
    bad_bool.write_text(
        json.dumps(
            {
                "norm_obs": "false",
                "norm_reward": False,
                "clip_obs": 10.0,
                "clip_reward": 10.0,
                "gamma": 0.99,
                "epsilon": 1e-8,
                "norm_obs_keys": None,
                "obs_rms": {"mean": [1.0], "var": [1.0], "count": 10.0},
                "ret_rms": None,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ArtifactError, match="boolean"):
        load_vec_normalize_stats(bad_bool)

    stats_1d = {
        "norm_obs": True,
        "norm_reward": False,
        "clip_obs": 10.0,
        "clip_reward": 10.0,
        "gamma": 0.99,
        "epsilon": 1e-8,
        "norm_obs_keys": None,
        "obs_rms": {"mean": [1.0], "var": [1.0], "count": 10.0},
        "ret_rms": None,
    }
    with pytest.raises(ArtifactError, match="broadcasting"):
        normalize_obs_with_stats(np.ones((2, 24), dtype=np.float32), stats_1d)

    # R09: validate_vec_normalize_stats_for_space for Box mismatch, Dict missing key / shape mismatch, and SB3 loader.
    import hashlib

    from gymnasium import spaces

    from examples.rl.training.sb3 import (
        validate_and_load_sb3_checkpoint,
        validate_vec_normalize_stats_for_space,
    )

    box_24 = spaces.Box(-np.inf, np.inf, shape=(24,), dtype=np.float32)
    with pytest.raises(ArtifactError, match="observation_space shape"):
        validate_vec_normalize_stats_for_space(stats_1d, box_24)

    dict_space = spaces.Dict(
        {
            "a": spaces.Box(-np.inf, np.inf, shape=(2,), dtype=np.float32),
            "b": spaces.Box(-np.inf, np.inf, shape=(3,), dtype=np.float32),
        }
    )
    stats_missing = dict(
        stats_1d, obs_rms={"a": {"mean": [0.0, 0.0], "var": [1.0, 1.0], "count": 10.0}}
    )
    with pytest.raises(ArtifactError, match="missing key"):
        validate_vec_normalize_stats_for_space(stats_missing, dict_space)
    stats_bad_shape = dict(
        stats_1d,
        obs_rms={
            "a": {"mean": [0.0, 0.0], "var": [1.0, 1.0], "count": 10.0},
            "b": {"mean": [0.0, 0.0], "var": [1.0, 1.0], "count": 10.0},
        },
    )
    with pytest.raises(ArtifactError, match="shape"):
        validate_vec_normalize_stats_for_space(stats_bad_shape, dict_space)

    sb3_dir = tmp_path / "sb3_mismatch"
    assert (
        train_main(
            [
                "--robot",
                "xarm6",
                "--framework",
                "sb3",
                "--vec-normalize",
                "-B",
                "8",
                "--num-steps-per-env",
                "4",
                "--max-iterations",
                "1",
                "--device",
                "cpu",
                "--nthread",
                "2",
                "--skip-eval",
                "--log-dir",
                str(sb3_dir),
            ]
        )
        == 0
    )
    vn_path = sb3_dir / "model_0.vec_normalize.json"
    vn_path.write_text(json.dumps(stats_1d), encoding="utf-8")
    mf_path = sb3_dir / "model_0.checkpoint_manifest.json"
    mf = json.loads(mf_path.read_text(encoding="utf-8"))
    mf["vec_normalize_sha256"] = hashlib.sha256(vn_path.read_bytes()).hexdigest()
    mf_path.write_text(json.dumps(mf, indent=2), encoding="utf-8")
    with pytest.raises(ArtifactError, match="observation_space shape"):
        validate_and_load_sb3_checkpoint(sb3_dir / "model_0.zip", device="cpu")


def test_a08_reach_train_preserves_config_and_honors_explicit_servo_lag_off(tmp_path: Path) -> None:
    """A08: custom Reach config fields survive CLI defaults while explicit --servo-lag off overrides config."""
    import yaml

    from examples.rl.reach.evaluate import main as eval_main
    from examples.rl.reach.train import DEFAULT_CONFIG
    from examples.rl.reach.train import main as train_main

    train_config = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    train_config["environment"]["gravity_mode"] = "subtick_ff"
    train_config["environment"]["collision_sensitivity"] = 3
    train_config["environment"]["nthread"] = 1
    train_config["environment"]["servo_lag"] = "delay_lpf"
    train_config["train"]["actor"]["hidden_dims"] = [32, 32]
    train_config["train"]["critic"]["hidden_dims"] = [32, 32]
    custom_config = tmp_path / "custom_reach.yaml"
    custom_config.write_text(yaml.safe_dump(train_config, sort_keys=False), encoding="utf-8")

    run_dir = tmp_path / "reach_run"
    assert (
        train_main(
            [
                "--robot",
                "xarm6",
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
                "--skip-eval",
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
    assert saved["env"]["servo_lag"]["mode"] == "off"
    assert summary["gravity_mode"] == "subtick_ff"
    assert summary["collision_sensitivity"] == 3
    assert summary["nthread"] == 1
    assert summary["servo_lag"] == "off"
    assert (run_dir / "checkpoint_timings.jsonl").is_file()
    assert (
        eval_main(
            [
                "--checkpoint",
                str(run_dir / "model_0.pt"),
                "--episodes",
                "2",
                "--num-envs",
                "2",
                "--device",
                "cpu",
                "--seed",
                "17000",
            ]
        )
        == 0
    )


def test_a13_a15_a19_reach_substeps_cadence_bool_mask_and_rising_edge_c31() -> None:
    """A13, A15, A19: substeps=2 keeps 250Hz servo ticks; 1-D bool mask resets exact envs; C31 counts rising edges."""
    from examples.rl.core.batched_mujoco import BatchedArmSimulator

    # A13: substeps=2 executes 5 servo ticks at 4 ms (not 10 ticks at 2 ms).
    env_s2 = MuJoCoReachEnv(
        "xarm6", num_envs=1, device="cpu", substeps=2, servo_lag="delay_lpf", nthread=1, seed=7
    )
    try:
        ticks: list[float] = []
        orig_step = env_s2.sim.servo_lag_filter.step
        assert env_s2.sim.servo_lag_filter is not None

        def _spy_step(q_cmd, *, dt_s):
            ticks.append(float(dt_s))
            return orig_step(q_cmd, dt_s=dt_s)

        env_s2.sim.servo_lag_filter.step = _spy_step  # type: ignore[method-assign]
        env_s2.step(torch.ones((1, env_s2.num_actions), dtype=torch.float32) * 0.1)
        assert len(ticks) == 5
        assert all(abs(dt - 0.004) < 1e-12 for dt in ticks)
    finally:
        env_s2.close()

    # A15: 1-D boolean mask resets only True environments; float indices are rejected.
    env_m = MuJoCoReachEnv("xarm6", num_envs=3, device="cpu", nthread=1, seed=7)
    try:
        env_m.episode_length_buf[:] = torch.tensor([6, 7, 8], dtype=torch.int32)
        saved_targets = env_m.target_pos_np[:2].copy()
        env_m.reset_idx(np.array([False, False, True], dtype=bool))
        assert env_m.episode_length_buf.tolist() == [6, 7, 0]
        np.testing.assert_array_equal(env_m.target_pos_np[:2], saved_targets)
        with pytest.raises(TypeError, match="integer indices or 1-D boolean mask"):
            env_m.reset_idx(np.array([0.0, 1.0], dtype=np.float64))
        with pytest.raises(ValueError, match="boolean envs_idx mask"):
            env_m.reset_idx(np.array([True, False], dtype=bool))
    finally:
        env_m.close()

    # A19: sustained disturbance counts 1 rising edge regardless of dt (2ms vs 4ms), and roundtrips state_dict.
    for dt_s, n_ticks in ((0.002, 100), (0.004, 50)):
        sim = BatchedArmSimulator(
            "xarm6",
            num_envs=1,
            sim_dt=dt_s,
            gravity_mode="subtick_ff",
            collision_sensitivity=5,
            nthread=1,
        )
        try:
            q0 = np.array([0.0, 0.3, -0.8, 0.0, 0.0, 0.0], dtype=np.float64)
            sim.reset(q0)
            body_id = sim.model.body("link1").id
            sim._datas[0].xfrc_applied[body_id, 5] = 35.0
            q_cur = q0.copy()
            for _ in range(n_ticks):
                q_next = q_cur.copy()
                q_next[0] += 0.005 * (dt_s / 0.002)
                sim.step_subticks(q_cur[None, :], q_next[None, :], n_ticks=1, substeps=1)
                q_cur = q_next
            assert int(sim.collision_trigger_count[0]) == 1
            assert int(sim.collision_active_steps[0]) > 1
            snap = sim.state_dict()
            assert "collision_prev_triggered" in snap
            sim.load_state_dict(snap)
            sim._datas[0].xfrc_applied[body_id, 5] = 35.0
            # Continuing the same sustained collision does not double-count after load_state_dict.
            q_next = q_cur.copy()
            q_next[0] += 0.005 * (dt_s / 0.002)
            sim.step_subticks(q_cur[None, :], q_next[None, :], n_ticks=1, substeps=1)
            assert int(sim.collision_trigger_count[0]) == 1
        finally:
            sim.close()


def test_a16_sb3_vec_normalize_partial_dict_keys_reward_only_and_strict_types(
    tmp_path: Path,
) -> None:
    """A16: partial norm_obs_keys, reward-only VecNormalize, mixed bool/float rejection, and scalar ret_rms."""
    import gymnasium as gym
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    from examples.rl.training.sb3 import (
        apply_vec_normalize_stats,
        load_vec_normalize_stats,
        normalize_obs_with_stats,
        save_vec_normalize_stats,
        validate_vec_normalize_stats_for_space,
    )

    class _DictEnv(gym.Env):
        def __init__(self) -> None:
            self.observation_space = gym.spaces.Dict(
                {
                    "q": gym.spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32),
                    "flag": gym.spaces.Box(0.0, 1.0, shape=(1,), dtype=np.float32),
                }
            )
            self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)

        def reset(self, *, seed=None, options=None):
            return {
                "q": np.array([0.2, -0.3], dtype=np.float32),
                "flag": np.array([1.0], dtype=np.float32),
            }, {}

        def step(self, action):
            return (
                {
                    "q": np.array([0.4, -0.1], dtype=np.float32),
                    "flag": np.array([1.0], dtype=np.float32),
                },
                1.0,
                False,
                False,
                {},
            )

    # 1. Dict space with partial norm_obs_keys=["q"] round-trips cleanly.
    vn_dict = VecNormalize(
        DummyVecEnv([_DictEnv]), norm_obs=True, norm_obs_keys=["q"], norm_reward=False
    )
    vn_dict.reset()
    vn_dict.step(np.array([[0.0]], dtype=np.float32))
    p_dict = tmp_path / "dict_partial.json"
    save_vec_normalize_stats(vn_dict, p_dict)
    st_dict = load_vec_normalize_stats(p_dict)
    validate_vec_normalize_stats_for_space(st_dict, vn_dict.observation_space)
    vn_dict_2 = VecNormalize(
        DummyVecEnv([_DictEnv]), norm_obs=True, norm_obs_keys=["q"], norm_reward=False
    )
    apply_vec_normalize_stats(vn_dict_2, st_dict)
    out_obs = normalize_obs_with_stats(
        {"q": np.array([0.2, -0.3], dtype=np.float32), "flag": np.array([1.0], dtype=np.float32)},
        st_dict,
    )
    assert isinstance(out_obs, dict) and float(out_obs["flag"][0]) == pytest.approx(1.0)

    # 2. norm_obs=False, norm_reward=True saves, loads, validates, and normalizes obs as pass-through.
    vn_rew = VecNormalize(DummyVecEnv([_DictEnv]), norm_obs=False, norm_reward=True)
    vn_rew.reset()
    vn_rew.step(np.array([[0.0]], dtype=np.float32))
    p_rew = tmp_path / "reward_only.json"
    save_vec_normalize_stats(vn_rew, p_rew)
    st_rew = load_vec_normalize_stats(p_rew)
    validate_vec_normalize_stats_for_space(st_rew, vn_rew.observation_space)
    pass_obs = normalize_obs_with_stats(
        {"q": np.array([0.5, 0.6], dtype=np.float32), "flag": np.array([1.0], dtype=np.float32)},
        vn_rew,
    )
    assert isinstance(pass_obs, dict) and np.allclose(pass_obs["q"], [0.5, 0.6])

    # 3. Mixed [True, 0.5] mean and vector ret_rms are both rejected.
    bad_bool = {
        "norm_obs": True,
        "norm_reward": False,
        "clip_obs": 10.0,
        "clip_reward": 10.0,
        "gamma": 0.99,
        "epsilon": 1e-8,
        "norm_obs_keys": None,
        "obs_rms": {"mean": [True, 0.5], "var": [1.0, 1.0], "count": 2.0},
        "ret_rms": None,
    }
    p_bad_bool = tmp_path / "bad_bool.json"
    p_bad_bool.write_text(json.dumps(bad_bool), encoding="utf-8")
    with pytest.raises(ArtifactError, match="must not contain booleans"):
        load_vec_normalize_stats(p_bad_bool)

    bad_ret = dict(bad_bool)
    bad_ret["obs_rms"] = {"mean": [0.0, 0.5], "var": [1.0, 1.0], "count": 2.0}
    bad_ret["norm_reward"] = True
    bad_ret["ret_rms"] = {"mean": [0.0, 1.0], "var": [1.0, 1.0], "count": 2.0}
    p_bad_ret = tmp_path / "bad_ret.json"
    p_bad_ret.write_text(json.dumps(bad_ret), encoding="utf-8")
    with pytest.raises(ArtifactError, match="must be scalar"):
        load_vec_normalize_stats(p_bad_ret)
