# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, UFACTORY Inc.
"""Train the bare-arm Reach task on MuJoCo with RSL-RL or SB3 (JSON VecNormalize).

Records full end-to-end phase timings:
bootstrap, compile, smoke, train_loop (collect / update), periodic_eval,
blind_eval, visualize, package.
"""

from __future__ import annotations

import argparse
import json
import random
import re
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
from examples.rl.reach.env import build_reach_env_from_cfg  # noqa: E402
from examples.rl.training.artifacts import write_checkpoint_manifest  # noqa: E402
from examples.rl.training.reach_config import REACH_RL_ROBOTS  # noqa: E402
from examples.rl.training.reach_evaluation import (  # noqa: E402
    evaluate_fixed_targets,
    sample_reach_targets,
    summarize_reach_reports,
)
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
EXECUTOR_ACTION_CONTRACT = "normalized_joint_position_delta"


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _attach_rsl_rl_timers(
    runner: Any,
    metrics_path: Path,
    *,
    t_origin: float,
    checkpoint_times_path: Path | None = None,
) -> dict[str, Any]:
    """Measure per-iteration collection, learning, wall-clock elapsed, and checkpoint save completion times."""
    state: dict[str, Any] = {
        "iter": 0,
        "origin": float(t_origin),
        "loop_start": time.perf_counter(),
        "phase_start": time.perf_counter(),
        "collection_s": 0.0,
        "learning_s": 0.0,
        "checkpoint_save_s": 0.0,
        "rows": [],
        "checkpoints": [],
    }
    orig_update = runner.alg.update
    orig_save = runner.save

    def timed_update(*args: Any, **kwargs: Any) -> Any:
        t_u0 = time.perf_counter()
        collect_s = max(0.0, t_u0 - state["phase_start"])
        res = orig_update(*args, **kwargs)
        t_u1 = time.perf_counter()
        learn_s = max(0.0, t_u1 - t_u0)
        state["collection_s"] += collect_s
        state["learning_s"] += learn_s
        row = {
            "iter": state["iter"],
            "collection_s": collect_s,
            "learning_s": learn_s,
            "elapsed_s": t_u1 - state["loop_start"],
            "wall_elapsed_s": t_u1 - state["origin"],
        }
        state["rows"].append(row)
        state["iter"] += 1
        state["phase_start"] = t_u1
        return res

    def timed_save(*args: Any, **kwargs: Any) -> Any:
        t_s0 = time.perf_counter()
        res = orig_save(*args, **kwargs)
        t_s1 = time.perf_counter()
        dt_save = max(0.0, t_s1 - t_s0)
        state["checkpoint_save_s"] += dt_save
        ckpt_iter: int | None = None
        if args:
            m = re.search(r"model_(\d+)\.pt$", str(args[0]))
            if m:
                ckpt_iter = int(m.group(1))
        if ckpt_iter is None:
            ckpt_iter = max(0, int(state["iter"]))
        state["checkpoints"].append(
            {
                "iter": ckpt_iter,
                "save_s": dt_save,
                "saved_wall_s": t_s1 - state["origin"],
            }
        )
        state["phase_start"] = time.perf_counter()
        return res

    runner.alg.update = timed_update
    runner.save = timed_save

    def flush() -> None:
        if state["rows"]:
            metrics_path.write_text(
                "\n".join(json.dumps(r) for r in state["rows"]) + "\n",
                encoding="utf-8",
            )
        if checkpoint_times_path is not None and state["checkpoints"]:
            checkpoint_times_path.write_text(
                "\n".join(json.dumps(r) for r in state["checkpoints"]) + "\n",
                encoding="utf-8",
            )

    state["flush"] = flush
    return state


def _run_blind_eval(
    robot: str,
    policy: Any,
    env_cfg: dict[str, Any],
    *,
    device: str,
    reward_cfg: dict[str, float] | None,
    eval_seeds: list[int],
    episodes: int,
    eval_envs: int,
) -> dict[str, Any]:
    eval_env = build_reach_env_from_cfg(
        robot,
        env_cfg,
        num_envs=eval_envs,
        device=device,
        reward_cfg=reward_cfg,
        seed=eval_seeds[0],
    )
    results: dict[str, Any] = {}
    try:
        for s in eval_seeds:
            targets = sample_reach_targets(
                eval_env.target_lower_np.tolist(), eval_env.target_upper_np.tolist(), episodes, s
            )
            reports = evaluate_fixed_targets(eval_env, policy, targets)
            results[str(s)] = summarize_reach_reports(reports)
    finally:
        eval_env.close()
    return results


def _sb3_cfg_from_train_config(
    train_section: dict[str, Any], *, num_envs: int, num_steps: int, seed: int
) -> dict[str, Any]:
    alg = train_section.get("algorithm", {})
    actor = train_section.get("actor", {})
    num_mb = max(1, int(alg.get("num_mini_batches", 4)))
    total_rollout = num_envs * num_steps
    return {
        "algorithm": "PPO",
        "n_steps": num_steps,
        "num_mini_batches": num_mb,
        "batch_size": max(1, total_rollout // num_mb),
        "activation": str(actor.get("activation", "elu")),
        "net_arch": list(actor.get("hidden_dims", [256, 256, 128])),
        "seed": seed,
        "ppo": {
            "learning_rate": float(alg.get("learning_rate", 3e-4)),
            "gamma": float(alg.get("gamma", 0.99)),
            "gae_lambda": float(alg.get("lam", 0.95)),
            "clip_range": float(alg.get("clip_param", 0.2)),
            "ent_coef": float(alg.get("entropy_coef", 0.001)),
            "vf_coef": float(alg.get("value_loss_coef", 1.0)),
            "max_grad_norm": float(alg.get("max_grad_norm", 1.0)),
            "n_epochs": int(alg.get("num_learning_epochs", 5)),
            "target_kl": alg.get("desired_kl", 0.01),
        },
    }


def main(argv: list[str] | None = None) -> int:
    t_bootstrap_start = time.perf_counter()
    parser = argparse.ArgumentParser(description="Train MuJoCo Reach RL (RSL-RL or SB3)")
    parser.add_argument("--robot", default="xarm6", choices=REACH_RL_ROBOTS)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--framework", choices=("rsl_rl", "sb3"), default="rsl_rl")
    parser.add_argument("-B", "--num-envs", type=int, default=None)
    parser.add_argument("--max-iterations", type=int, default=None)
    parser.add_argument("--num-steps-per-env", type=int, default=None)
    parser.add_argument("--save-interval", type=int, default=None)
    parser.add_argument("--substeps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--nthread", type=int, default=None)
    parser.add_argument("--gravity-mode", choices=("gravcomp", "subtick_ff", "none"), default=None)
    parser.add_argument("--servo-lag", choices=SERVO_LAG_MODES, default=None)
    parser.add_argument("--collision-sensitivity", type=int, default=None)
    parser.add_argument(
        "--vec-normalize", action="store_true", help="Enable JSON VecNormalize for SB3"
    )
    parser.add_argument("--eval-episodes", type=int, default=512)
    parser.add_argument("--eval-seeds", type=int, nargs="+", default=[17000, 17001])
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
    save_interval = int(
        args.save_interval
        if args.save_interval is not None
        else train_config["train"].get("save_interval", max_iters)
    )
    _seed_all(args.seed)

    log_dir: Path = args.log_dir
    log_dir.mkdir(parents=True, exist_ok=True)
    timings: dict[str, float] = {
        "import_s": _IMPORT_S,
        "bootstrap_s": time.perf_counter() - t_bootstrap_start,
    }

    t0 = time.perf_counter()
    env = build_reach_env_from_cfg(
        args.robot,
        env_cfg,
        num_envs=num_envs,
        device=args.device,
        reward_cfg=dict(train_config["reward"]),
        gravity_mode=args.gravity_mode,
        servo_lag=args.servo_lag,
        collision_sensitivity=args.collision_sensitivity,
        nthread=args.nthread,
        substeps=args.substeps,
        seed=args.seed,
    )
    timings["build_s"] = time.perf_counter() - t0
    timings["compile_init_s"] = timings["build_s"]

    try:
        # Warmup / smoke step
        t0 = time.perf_counter()
        env.reset()
        env.step(torch.zeros((num_envs, env.num_actions), device=args.device))
        env.reset()
        timings["warmup_s"] = time.perf_counter() - t0
        timings["smoke_s"] = timings["warmup_s"]

        eval_results: dict[str, Any] = {}
        collect_s_total: float | None = None
        learn_s_total: float | None = None
        save_s_total = 0.0

        if args.framework == "rsl_rl":
            from rsl_rl.runners import OnPolicyRunner

            train_cfg = deepcopy(train_config["train"])
            train_cfg["num_steps_per_env"] = num_steps
            train_cfg["seed"] = args.seed
            train_cfg["runner"]["max_iterations"] = max_iters
            train_cfg["runner"]["experiment_name"] = log_dir.name
            train_cfg["save_interval"] = max(1, save_interval)
            config_payload = {
                "task": "reach",
                "robot": args.robot,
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
            timer_state = _attach_rsl_rl_timers(
                runner,
                log_dir / "training_metrics.jsonl",
                t_origin=_T_IMPORT_START,
                checkpoint_times_path=log_dir / "checkpoint_timings.jsonl",
            )

            t0 = time.perf_counter()
            timer_state["loop_start"] = t0
            timer_state["phase_start"] = t0
            runner.learn(
                num_learning_iterations=max_iters,
                init_at_random_ep_len=bool(env_cfg.get("randomize_initial_episode_length", True)),
            )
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
                task="reach",
                robot=args.robot,
                config=config_payload,
                executor_action_contract=EXECUTOR_ACTION_CONTRACT,
                servo_lag=env.sim.servo_lag_config.as_dict(),
                collision_sensitivity=env.sim.collision_sensitivity,
                env_contract=env.cfg,
            )
            save_s_total += time.perf_counter() - t_m0
            if not args.skip_eval:
                t0 = time.perf_counter()
                policy = rsl_rl_inference_policy(runner.get_inference_policy(device=args.device))
                eval_results = _run_blind_eval(
                    args.robot,
                    policy,
                    env.cfg,
                    device=args.device,
                    reward_cfg=dict(train_config["reward"]),
                    eval_seeds=args.eval_seeds,
                    episodes=args.eval_episodes,
                    eval_envs=min(128, args.eval_episodes),
                )
                timings["blind_eval_s"] = time.perf_counter() - t0
        else:
            from stable_baselines3.common.vec_env import VecNormalize

            sb3_env = Sb3VecEnvWrapper(
                env,
                randomize_initial_episode_length=bool(
                    env_cfg.get("randomize_initial_episode_length", True)
                ),
            )
            vec_norm: VecNormalize | None = None
            vec_env: Any = sb3_env
            if args.vec_normalize:
                vec_norm = VecNormalize(
                    sb3_env, norm_obs=True, norm_reward=False, clip_obs=10.0, gamma=0.99
                )
                vec_env = vec_norm

            sb3_cfg = _sb3_cfg_from_train_config(
                train_config["train"], num_envs=num_envs, num_steps=num_steps, seed=args.seed
            )
            config_payload = {
                "task": "reach",
                "robot": args.robot,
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
                task="reach",
                robot=args.robot,
                config=config_payload,
                executor_action_contract=EXECUTOR_ACTION_CONTRACT,
                vec_normalize=vec_norm,
                algorithm="PPO",
                servo_lag=env.sim.servo_lag_config.as_dict(),
                collision_sensitivity=env.sim.collision_sensitivity,
                env_contract=env.cfg,
            )
            save_s_total = time.perf_counter() - t_s0
            if not args.skip_eval:
                t0 = time.perf_counter()
                policy = sb3_inference_policy(
                    model, device=args.device, vec_normalize=vec_norm, deterministic=True
                )
                eval_results = _run_blind_eval(
                    args.robot,
                    policy,
                    env.cfg,
                    device=args.device,
                    reward_cfg=dict(train_config["reward"]),
                    eval_seeds=args.eval_seeds,
                    episodes=args.eval_episodes,
                    eval_envs=min(128, args.eval_episodes),
                )
                timings["blind_eval_s"] = time.perf_counter() - t0
    finally:
        env.close()

    t_pkg = time.perf_counter()
    timings["checkpoint_save_s"] = save_s_total
    timings["periodic_eval_s"] = 0.0
    timings["visualize_s"] = 0.0
    timings.setdefault("blind_eval_s", 0.0)
    total_env_steps = num_envs * num_steps * max_iters
    train_fps = total_env_steps / max(timings["train_loop_s"], 1e-9)
    timings["package_s"] = time.perf_counter() - t_pkg
    timings["end_to_end_s"] = time.perf_counter() - t_bootstrap_start

    summary = {
        "engine": "ufactory_mujoco",
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "robot": args.robot,
        "framework": args.framework,
        "vec_normalize": bool(args.vec_normalize),
        "num_envs": num_envs,
        "num_steps_per_env": num_steps,
        "max_iterations": max_iters,
        "save_interval": save_interval,
        "substeps": env.substeps,
        "total_env_steps": total_env_steps,
        "seed": args.seed,
        "device": args.device,
        "nthread": env.sim.nthread,
        "requested_gravity_mode": env.sim.requested_gravity_mode,
        "gravity_mode": env.sim.gravity_mode,
        "servo_lag": env.sim.servo_lag_config.mode,
        "servo_lag_config": env.sim.servo_lag_config.as_dict(),
        "collision_sensitivity": env.sim.collision_sensitivity,
        "train_fps": train_fps,
        "collection_s": collect_s_total,
        "learning_s": learn_s_total,
        "timings_s": timings,
        "eval": eval_results,
    }
    (log_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
