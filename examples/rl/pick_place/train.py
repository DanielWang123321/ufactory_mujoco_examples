# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, UFACTORY Inc.
"""Train the xArm6 + Gripper G2 tabletop pick-and-place task (RSL-RL or SB3 + JSON VecNormalize)."""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_T_IMPORT_START = time.perf_counter()
import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from ufactory_mujoco.servo_lag import SERVO_LAG_MODES  # noqa: E402

import common  # noqa: E402, F401
from examples.rl.pick_place.env import NOSLIP_MODES, build_pick_place_env_from_cfg  # noqa: E402
from examples.rl.pick_place.evaluate import evaluate_env, make_spawns  # noqa: E402
from examples.rl.training.artifacts import write_checkpoint_manifest  # noqa: E402
from examples.rl.training.pick_place_config import PICK_PLACE_ACTION_CONTRACT, PICK_PLACE_ROBOT  # noqa: E402
from examples.rl.training.rsl_rl import RslRlVecEnvWrapper, rsl_rl_inference_policy  # noqa: E402
from examples.rl.training.sb3 import (  # noqa: E402
    IterationTimingCallback,
    Sb3VecEnvWrapper,
    build_sb3_ppo_model,
    save_sb3_checkpoint,
    sb3_inference_policy,
)

_IMPORT_S = time.perf_counter() - _T_IMPORT_START
DEFAULT_CONFIG = Path(__file__).with_name("train_config.yaml")
_ = make_spawns


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _install_fixed_lr_std_guard_and_timers(
    runner: Any, train_cfg: dict[str, Any], metrics_path: Path
) -> dict[str, Any]:
    alg_cfg = train_cfg.get("algorithm", {})
    fixed_lr = str(alg_cfg.get("schedule", "")).lower() == "fixed"
    expected_lr = float(alg_cfg.get("learning_rate", 3e-4))
    state: dict[str, Any] = {
        "iter": 0,
        "loop_start": time.perf_counter(),
        "phase_start": time.perf_counter(),
        "collection_s": 0.0,
        "learning_s": 0.0,
        "checkpoint_save_s": 0.0,
        "rows": [],
    }
    original_update = runner.alg.update
    original_save = runner.save

    def guarded_timed_update(*args: Any, **kwargs: Any) -> Any:
        t_u0 = time.perf_counter()
        collect_s = max(0.0, t_u0 - state["phase_start"])
        result = original_update(*args, **kwargs)
        if fixed_lr:
            if hasattr(runner.alg, "actor"):
                dist = getattr(runner.alg.actor, "distribution", None)
                with torch.no_grad():
                    if dist is not None and hasattr(dist, "std_param"):
                        dist.std_param.clamp_(min=0.16, max=0.65)
                    elif dist is not None and hasattr(dist, "log_std_param"):
                        dist.log_std_param.clamp_(min=math.log(0.16), max=math.log(0.65))
                    elif hasattr(runner.alg.actor, "std"):
                        runner.alg.actor.std.clamp_(min=0.16, max=0.65)
                    elif hasattr(runner.alg.actor, "log_std"):
                        runner.alg.actor.log_std.clamp_(min=math.log(0.16), max=math.log(0.65))
            actual_lr = float(runner.alg.learning_rate)
            if not math.isclose(actual_lr, expected_lr, rel_tol=1e-9, abs_tol=1e-12):
                raise RuntimeError(
                    f"fixed learning rate drifted: expected {expected_lr}, got {actual_lr}"
                )
        t_u1 = time.perf_counter()
        learn_s = max(0.0, t_u1 - t_u0)
        state["collection_s"] += collect_s
        state["learning_s"] += learn_s
        state["rows"].append(
            {
                "iter": state["iter"],
                "collection_s": collect_s,
                "learning_s": learn_s,
                "elapsed_s": t_u1 - state["loop_start"],
            }
        )
        state["iter"] += 1
        state["phase_start"] = t_u1
        return result

    def timed_save(*args: Any, **kwargs: Any) -> Any:
        t_s0 = time.perf_counter()
        res = original_save(*args, **kwargs)
        state["checkpoint_save_s"] += max(0.0, time.perf_counter() - t_s0)
        state["phase_start"] = time.perf_counter()
        return res

    runner.alg.update = guarded_timed_update
    runner.save = timed_save

    def flush() -> None:
        if state["rows"]:
            metrics_path.write_text(
                "\n".join(json.dumps(r) for r in state["rows"]) + "\n", encoding="utf-8"
            )

    state["flush"] = flush
    return state


def _sb3_cfg_from_train_config(
    train_section: dict[str, Any], *, num_envs: int, num_steps: int, seed: int
) -> dict[str, Any]:
    alg = train_section.get("algorithm", {})
    actor = train_section.get("actor", {})
    dist_cfg = actor.get("distribution_cfg", {}) or {}
    num_mb = max(1, int(alg.get("num_mini_batches", 8)))
    total_rollout = num_envs * num_steps
    return {
        "algorithm": "PPO",
        "n_steps": num_steps,
        "num_mini_batches": num_mb,
        "batch_size": max(1, total_rollout // num_mb),
        "activation": str(actor.get("activation", "elu")),
        "net_arch": list(actor.get("hidden_dims", [256, 256])),
        "log_std_init": math.log(float(dist_cfg.get("init_std", 0.50))),
        "seed": seed,
        "ppo": {
            "learning_rate": float(alg.get("learning_rate", 3e-4)),
            "gamma": float(alg.get("gamma", 0.995)),
            "gae_lambda": float(alg.get("lam", 0.95)),
            "clip_range": float(alg.get("clip_param", 0.2)),
            "ent_coef": float(alg.get("entropy_coef", 0.005)),
            "vf_coef": float(alg.get("value_loss_coef", 1.0)),
            "max_grad_norm": float(alg.get("max_grad_norm", 1.0)),
            "n_epochs": int(alg.get("num_learning_epochs", 5)),
            "target_kl": alg.get("desired_kl", 0.01),
        },
    }


def main(argv: list[str] | None = None) -> int:
    t_bootstrap_start = time.perf_counter()
    parser = argparse.ArgumentParser(description="Train MuJoCo Pick-Place v5 (RSL-RL or SB3)")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--framework", choices=("rsl_rl", "sb3"), default="rsl_rl")
    parser.add_argument("-B", "--num-envs", type=int, default=None)
    parser.add_argument("--max-iterations", type=int, default=None)
    parser.add_argument("--num-steps-per-env", type=int, default=None)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--nthread", type=int, default=None)
    parser.add_argument("--noslip-mode", choices=NOSLIP_MODES, default=None)
    parser.add_argument("--gravity-mode", choices=("gravcomp", "subtick_ff"), default=None)
    parser.add_argument("--servo-lag", choices=SERVO_LAG_MODES, default=None)
    parser.add_argument("--collision-sensitivity", type=int, default=None)
    parser.add_argument(
        "--vec-normalize", action="store_true", help="Enable JSON VecNormalize for SB3"
    )
    parser.add_argument("--eval-episodes", type=int, default=64)
    parser.add_argument("--eval-seed", type=int, default=17000)
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--log-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    train_config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    env_cfg = deepcopy(train_config["environment"])
    num_envs = int(args.num_envs if args.num_envs is not None else env_cfg["num_envs"])
    max_iters = int(
        args.max_iterations
        if args.max_iterations is not None
        else train_config["train"]["runner"]["max_iterations"]
    )
    num_steps = int(
        args.num_steps_per_env
        if args.num_steps_per_env is not None
        else train_config["train"]["num_steps_per_env"]
    )
    _seed_all(args.seed)

    log_dir: Path = args.log_dir
    log_dir.mkdir(parents=True, exist_ok=True)
    timings: dict[str, float] = {
        "import_s": _IMPORT_S,
        "bootstrap_s": time.perf_counter() - t_bootstrap_start,
    }

    t0 = time.perf_counter()
    env = build_pick_place_env_from_cfg(
        env_cfg,
        num_envs=num_envs,
        device=args.device,
        reward_cfg=dict(train_config["reward"]),
        noslip_mode=args.noslip_mode,
        gravity_mode=args.gravity_mode,
        servo_lag=args.servo_lag,
        collision_sensitivity=args.collision_sensitivity,
        nthread=args.nthread,
        seed=args.seed,
    )
    timings["build_s"] = time.perf_counter() - t0
    timings["compile_init_s"] = timings["build_s"]

    try:
        t0 = time.perf_counter()
        env.reset()
        env.step(torch.zeros((num_envs, env.num_actions), device=args.device))
        env.reset()
        timings["warmup_s"] = time.perf_counter() - t0
        timings["smoke_s"] = timings["warmup_s"]

        eval_summary: dict[str, Any] = {}
        eval_budget: dict[str, Any] = {}
        collect_s_total: float | None = None
        learn_s_total: float | None = None
        save_s_total = 0.0
        train_metrics_tail: dict[str, float] = {}

        if args.framework == "rsl_rl":
            from rsl_rl.runners import OnPolicyRunner

            train_cfg = deepcopy(train_config["train"])
            train_cfg["num_steps_per_env"] = num_steps
            train_cfg["seed"] = args.seed
            train_cfg["runner"]["max_iterations"] = max_iters
            train_cfg["runner"]["experiment_name"] = log_dir.name
            train_cfg["save_interval"] = max(1, max_iters)
            config_payload = {
                "task": "pick_place",
                "robot": PICK_PLACE_ROBOT,
                "framework": args.framework,
                "seed": args.seed,
                "env": env.cfg,
                "reward": dict(train_config["reward"]),
                "train": train_cfg,
                "num_steps_per_env": num_steps,
                "max_iterations": max_iters,
                "total_env_steps": num_envs * num_steps * max_iters,
            }
            (log_dir / "config.yaml").write_text(
                yaml.safe_dump(config_payload, sort_keys=False), encoding="utf-8"
            )

            rsl_env = RslRlVecEnvWrapper(env)
            runner = OnPolicyRunner(
                rsl_env, deepcopy(train_cfg), log_dir=str(log_dir), device=args.device
            )
            timer_state = _install_fixed_lr_std_guard_and_timers(
                runner, train_cfg, log_dir / "training_metrics.jsonl"
            )

            t0 = time.perf_counter()
            timer_state["loop_start"] = t0
            timer_state["phase_start"] = t0
            runner.learn(num_learning_iterations=max_iters, init_at_random_ep_len=False)
            timings["train_loop_s"] = time.perf_counter() - t0
            timer_state["flush"]()
            collect_s_total = float(timer_state["collection_s"])
            learn_s_total = float(timer_state["learning_s"])
            save_s_total = float(timer_state["checkpoint_save_s"])

            ckpt_path = log_dir / f"model_{max_iters - 1}.pt"
            if not ckpt_path.is_file():
                pts = sorted(log_dir.glob("model_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
                ckpt_path = pts[-1]
            t_m0 = time.perf_counter()
            write_checkpoint_manifest(
                ckpt_path,
                framework="rsl_rl",
                algorithm="PPO",
                task="pick_place",
                robot=PICK_PLACE_ROBOT,
                config=config_payload,
                executor_action_contract=PICK_PLACE_ACTION_CONTRACT,
                servo_lag=env.servo_lag_config.as_dict(),
                collision_sensitivity=env.collision_sensitivity,
                env_contract=env.cfg,
            )
            save_s_total += time.perf_counter() - t_m0
            if not args.skip_eval:
                t_eval_start = time.perf_counter()
                eval_num_envs = min(64, args.eval_episodes)
                eval_env = build_pick_place_env_from_cfg(
                    env.cfg,
                    num_envs=eval_num_envs,
                    device=args.device,
                    reward_cfg=dict(train_config["reward"]),
                    seed=args.eval_seed,
                )
                timings["eval_build_s"] = time.perf_counter() - t_eval_start
                try:
                    t_roll = time.perf_counter()
                    policy = rsl_rl_inference_policy(
                        runner.get_inference_policy(device=args.device), stochastic_output=False
                    )
                    eval_summary, _ = evaluate_env(
                        eval_env, policy, episodes=args.eval_episodes, seed=args.eval_seed
                    )
                    timings["eval_rollout_s"] = time.perf_counter() - t_roll
                    eval_budget = {
                        "eval_num_envs": eval_num_envs,
                        "scored_episodes": int(args.eval_episodes),
                        "total_env_steps": int(eval_env.total_env_steps),
                        "eval_build_s": round(timings["eval_build_s"], 4),
                        "eval_rollout_s": round(timings["eval_rollout_s"], 4),
                    }
                finally:
                    eval_env.close()
                timings["blind_eval_s"] = time.perf_counter() - t_eval_start
        else:
            from stable_baselines3.common.vec_env import VecNormalize

            sb3_env = Sb3VecEnvWrapper(env)
            vec_norm: VecNormalize | None = None
            vec_env: Any = sb3_env
            if args.vec_normalize:
                vec_norm = VecNormalize(
                    sb3_env, norm_obs=True, norm_reward=False, clip_obs=10.0, gamma=0.995
                )
                vec_env = vec_norm

            sb3_cfg = _sb3_cfg_from_train_config(
                train_config["train"], num_envs=num_envs, num_steps=num_steps, seed=args.seed
            )
            config_payload = {
                "task": "pick_place",
                "robot": PICK_PLACE_ROBOT,
                "framework": args.framework,
                "seed": args.seed,
                "env": env.cfg,
                "reward": dict(train_config["reward"]),
                "train": sb3_cfg,
                "num_steps_per_env": num_steps,
                "max_iterations": max_iters,
                "total_env_steps": num_envs * num_steps * max_iters,
            }
            (log_dir / "config.yaml").write_text(
                yaml.safe_dump(config_payload, sort_keys=False), encoding="utf-8"
            )

            model = build_sb3_ppo_model(sb3_cfg, env=vec_env, num_envs=num_envs, device=args.device)
            timer_cb = IterationTimingCallback()
            total_steps = num_envs * num_steps * max_iters
            t0 = time.perf_counter()
            model.learn(total_timesteps=total_steps, reset_num_timesteps=True, callback=timer_cb)
            timings["train_loop_s"] = time.perf_counter() - t0
            if timer_cb.iterations:
                collect_s_total = sum(x["collection_s"] for x in timer_cb.iterations)
                learn_s_total = sum(x["learning_s"] for x in timer_cb.iterations)

            ckpt_path = log_dir / f"model_{max_iters - 1}.zip"
            t_s0 = time.perf_counter()
            save_sb3_checkpoint(
                model,
                ckpt_path,
                task="pick_place",
                robot=PICK_PLACE_ROBOT,
                config=config_payload,
                executor_action_contract=PICK_PLACE_ACTION_CONTRACT,
                vec_normalize=vec_norm,
                algorithm="PPO",
                servo_lag=env.servo_lag_config.as_dict(),
                collision_sensitivity=env.collision_sensitivity,
                env_contract=env.cfg,
            )
            save_s_total = time.perf_counter() - t_s0
            if not args.skip_eval:
                t_eval_start = time.perf_counter()
                eval_num_envs = min(64, args.eval_episodes)
                eval_env = build_pick_place_env_from_cfg(
                    env.cfg,
                    num_envs=eval_num_envs,
                    device=args.device,
                    reward_cfg=dict(train_config["reward"]),
                    seed=args.eval_seed,
                )
                timings["eval_build_s"] = time.perf_counter() - t_eval_start
                try:
                    t_roll = time.perf_counter()
                    policy = sb3_inference_policy(
                        model, device=args.device, vec_normalize=vec_norm, deterministic=True
                    )
                    eval_summary, _ = evaluate_env(
                        eval_env, policy, episodes=args.eval_episodes, seed=args.eval_seed
                    )
                    timings["eval_rollout_s"] = time.perf_counter() - t_roll
                    eval_budget = {
                        "eval_num_envs": eval_num_envs,
                        "scored_episodes": int(args.eval_episodes),
                        "total_env_steps": int(eval_env.total_env_steps),
                        "eval_build_s": round(timings["eval_build_s"], 4),
                        "eval_rollout_s": round(timings["eval_rollout_s"], 4),
                    }
                finally:
                    eval_env.close()
                timings["blind_eval_s"] = time.perf_counter() - t_eval_start
    finally:
        env.close()

    t_pkg = time.perf_counter()
    timings["checkpoint_save_s"] = save_s_total
    timings["periodic_eval_s"] = 0.0
    timings["visualize_s"] = 0.0
    timings.setdefault("blind_eval_s", 0.0)
    timings.setdefault("eval_build_s", 0.0)
    timings.setdefault("eval_rollout_s", 0.0)
    total_env_steps = num_envs * num_steps * max_iters
    timings["package_s"] = time.perf_counter() - t_pkg
    timings["end_to_end_s"] = time.perf_counter() - t_bootstrap_start

    summary = {
        "engine": "ufactory_mujoco",
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "robot": PICK_PLACE_ROBOT,
        "framework": args.framework,
        "vec_normalize": bool(args.vec_normalize),
        "num_envs": num_envs,
        "num_steps_per_env": num_steps,
        "max_iterations": max_iters,
        "total_env_steps": total_env_steps,
        "seed": args.seed,
        "device": args.device,
        "nthread": env.nthread,
        "noslip_mode": env.noslip_mode,
        "requested_gravity_mode": env.requested_gravity_mode,
        "gravity_mode": env.gravity_mode,
        "servo_lag": env.servo_lag_config.mode,
        "servo_lag_config": env.servo_lag_config.as_dict(),
        "collision_sensitivity": env.collision_sensitivity,
        "train_fps": total_env_steps / max(timings["train_loop_s"], 1e-9),
        "collection_s": collect_s_total,
        "learning_s": learn_s_total,
        "train_metrics_tail": train_metrics_tail,
        "timings_s": timings,
        "eval_budget": eval_budget,
        "eval": eval_summary,
    }
    (log_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
