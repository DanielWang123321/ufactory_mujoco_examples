# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, UFACTORY Inc.
"""Evaluate a saved MuJoCo Reach checkpoint (RSL-RL or SB3 with JSON VecNormalize)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

import common  # noqa: E402, F401
from examples.rl.reach.env import build_reach_env_from_cfg  # noqa: E402
from examples.rl.training.artifacts import (  # noqa: E402
    detect_checkpoint_framework,
    load_and_verify_checkpoint_config,
)
from examples.rl.training.reach_evaluation import (  # noqa: E402
    evaluate_fixed_targets,
    sample_reach_targets,
    summarize_reach_reports,
)
from examples.rl.training.rsl_rl import RslRlVecEnvWrapper, rsl_rl_inference_policy  # noqa: E402
from examples.rl.training.sb3 import sb3_inference_policy, validate_and_load_sb3_checkpoint  # noqa: E402

EXECUTOR_ACTION_CONTRACT = "normalized_joint_position_delta"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate MuJoCo Reach checkpoint")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=512)
    parser.add_argument("--num-envs", type=int, default=128)
    parser.add_argument("--seed", type=int, nargs="+", default=[17000, 17001])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--min-success-rate", type=float, default=None)
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args(argv)

    ckpt = args.checkpoint
    fw = detect_checkpoint_framework(ckpt)
    manifest, cfg = load_and_verify_checkpoint_config(
        ckpt,
        expected_task="reach",
        expected_action_contract=EXECUTOR_ACTION_CONTRACT,
        verify_hashes=True,
    )
    env_cfg = cfg["env"]
    env = build_reach_env_from_cfg(
        manifest.robot,
        env_cfg,
        num_envs=min(args.num_envs, args.episodes),
        device=args.device,
        reward_cfg=cfg.get("reward"),
        seed=args.seed[0],
    )
    try:
        policy: Any
        if fw == "rsl_rl":
            from rsl_rl.runners import OnPolicyRunner

            if "train" not in cfg or not isinstance(cfg["train"], dict):
                raise RuntimeError(
                    f"checkpoint config {ckpt.parent / 'config.yaml'} missing saved 'train' section"
                )
            runner = OnPolicyRunner(
                RslRlVecEnvWrapper(env), cfg["train"], log_dir=None, device=args.device
            )
            loaded = torch.load(ckpt, map_location="cpu", weights_only=True)
            runner.alg.load(loaded, None, strict=True)
            policy = rsl_rl_inference_policy(runner.get_inference_policy(device=args.device))
        else:
            model, vec_stats, _ = validate_and_load_sb3_checkpoint(
                ckpt, env=None, device=args.device
            )
            policy = sb3_inference_policy(
                model, device=args.device, vec_normalize=vec_stats, deterministic=True
            )

        summaries: dict[str, Any] = {}
        ok = True
        for s in args.seed:
            targets = sample_reach_targets(
                env.target_lower_np.tolist(), env.target_upper_np.tolist(), args.episodes, s
            )
            summary = summarize_reach_reports(evaluate_fixed_targets(env, policy, targets))
            summaries[str(s)] = summary
            if (
                args.min_success_rate is not None
                and summary["success_rate"] < args.min_success_rate
            ):
                ok = False
    finally:
        env.close()

    payload = {
        "checkpoint": str(ckpt),
        "framework": fw,
        "robot": manifest.robot,
        "seeds": summaries,
    }
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
