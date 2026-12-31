# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, UFACTORY Inc.
"""Strict evaluation CLI for MuJoCoPickPlaceEnv (expert, zero policy, or checkpoint)."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from ufactory_mujoco.servo_lag import SERVO_LAG_MODES  # noqa: E402

import common  # noqa: E402, F401
from examples.rl.pick_place.env import (
    NOSLIP_MODES,
    MuJoCoPickPlaceEnv,
    build_pick_place_env_from_cfg,
)  # noqa: E402
from examples.rl.pick_place.expert import PickPlaceExpert  # noqa: E402
from examples.rl.training.artifacts import (  # noqa: E402
    detect_checkpoint_framework,
    load_and_verify_checkpoint_config,
)
from examples.rl.training.pick_place_config import (  # noqa: E402
    PICK_PLACE_ACTION_CONTRACT,
    SPAWN_XY_LOWER,
    SPAWN_XY_UPPER,
)
from examples.rl.training.rsl_rl import RslRlVecEnvWrapper, rsl_rl_inference_policy  # noqa: E402
from examples.rl.training.sb3 import sb3_inference_policy, validate_and_load_sb3_checkpoint  # noqa: E402


def make_spawns(
    episodes: int,
    seed: int = 17000,
    lower: Sequence[float] = SPAWN_XY_LOWER,
    upper: Sequence[float] = SPAWN_XY_UPPER,
) -> np.ndarray:
    """Dedicated CPU generator matching ufactory_genesis evaluate.py byte-for-byte."""
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    lo = torch.tensor(lower, dtype=torch.float32, device="cpu")
    hi = torch.tensor(upper, dtype=torch.float32, device="cpu")
    return (
        lo + torch.rand(int(episodes), 2, generator=generator, device="cpu") * (hi - lo)
    ).numpy()


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        raise RuntimeError("evaluation finished no episodes")
    out: dict[str, Any] = {"episodes": len(records)}
    for key in (
        "success",
        "drag_failed",
        "tilt_failed",
        "dropped",
        "press_failed",
        "high_release",
        "collision_failed",
        "timeout",
        "release_confirmed",
        "ever_carried",
        "ever_lifted_clear",
        "touchdown_seen",
    ):
        count = sum(int(bool(r[key])) for r in records)
        out[key] = count
        out[f"{key}_rate"] = count / len(records)
    for key in (
        "max_drag_mm",
        "max_tilt_deg",
        "target_error_mm",
        "steps",
        "press_mm",
        "release_height_mm",
        "max_table_force_n",
        "max_place_table_force_n",
        "max_held_table_force_n",
        "max_robot_table_force_n",
        "return",
    ):
        vals = [float(r[key]) for r in records]
        out[key] = {
            "mean": float(np.mean(vals)),
            "median": float(np.median(vals)),
            "p95": float(np.percentile(vals, 95)),
            "max": float(np.max(vals)),
        }
    return out


def evaluate_env(
    env: MuJoCoPickPlaceEnv,
    policy: Callable[[Any], torch.Tensor] | None,
    *,
    episodes: int = 64,
    seed: int = 17000,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    spawns = make_spawns(episodes, seed=seed)
    obs, _ = env.set_evaluation_spawns(spawns)
    if policy is None:
        policy = PickPlaceExpert(env)
    records: dict[int, dict[str, Any]] = {}
    t0 = time.monotonic()
    start_steps = env.total_env_steps
    with torch.inference_mode():
        while len(records) < episodes:
            actions = policy(obs)
            obs, _, terminated, truncated, info = env.step(actions)
            done = terminated | truncated
            idx = done.nonzero(as_tuple=False).squeeze(-1)
            if idx.numel():
                terminal = {k: v[idx].cpu().tolist() for k, v in info["terminal"].items()}
                for j in range(idx.numel()):
                    rec = {k: v[j] for k, v in terminal.items()}
                    sid = int(rec["scenario_id"])
                    if 0 <= sid < episodes and sid not in records:
                        records[sid] = rec
    rows = [records[i] for i in range(episodes)]
    summary = summarize(rows)
    elapsed = max(1e-9, time.monotonic() - t0)
    summary["seconds"] = elapsed
    summary["transitions_per_second"] = (env.total_env_steps - start_steps) / elapsed
    summary["spawn_sha256"] = hashlib.sha256(spawns.tobytes()).hexdigest()
    summary["seed"] = int(seed)
    summary["env_version"] = int(env.cfg["env_version"])
    return summary, rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate MuJoCo Pick-Place v5")
    parser.add_argument("--expert", action="store_true")
    parser.add_argument("--zero-policy", action="store_true")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--episodes", type=int, default=64)
    parser.add_argument("-B", "--num-envs", type=int, default=32)
    parser.add_argument("--seed", type=int, default=17000)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--nthread", type=int, default=16)
    parser.add_argument("--noslip-mode", choices=NOSLIP_MODES, default="primal")
    parser.add_argument("--servo-lag", choices=SERVO_LAG_MODES, default="off")
    parser.add_argument("--min-success-rate", type=float, default=None)
    parser.add_argument("--max-press-mm", type=float, default=1.0)
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args(argv)

    mode_count = sum(bool(x) for x in (args.expert, args.zero_policy, args.checkpoint is not None))
    if mode_count != 1:
        parser.error("specify exactly one of --expert, --zero-policy, or --checkpoint")

    noslip_mode = args.noslip_mode
    lag_mode = args.servo_lag
    fw: str | None = None
    if args.checkpoint is not None:
        fw = detect_checkpoint_framework(args.checkpoint)
        _manifest, cfg = load_and_verify_checkpoint_config(
            args.checkpoint,
            expected_task="pick_place",
            expected_action_contract=PICK_PLACE_ACTION_CONTRACT,
            verify_hashes=True,
        )
        env_cfg = cfg["env"]
        noslip_mode = str(env_cfg.get("noslip_mode", noslip_mode))
        lag_mode = str(env_cfg.get("servo_lag", {}).get("mode", lag_mode))
        env = build_pick_place_env_from_cfg(
            env_cfg,
            num_envs=min(args.num_envs, args.episodes),
            device=args.device,
            reward_cfg=cfg.get("reward"),
            seed=args.seed,
        )
    else:
        env = MuJoCoPickPlaceEnv(
            num_envs=min(args.num_envs, args.episodes),
            device=args.device,
            nthread=args.nthread,
            noslip_mode=noslip_mode,  # type: ignore[arg-type]
            servo_lag=None if lag_mode == "off" else lag_mode,
            collision_sensitivity=0,
            seed=args.seed,
        )
    try:
        policy: Callable[[Any], torch.Tensor] | None
        if args.expert:
            policy = None
        elif args.zero_policy:

            def _zero(_obs: Any) -> torch.Tensor:
                return torch.zeros(
                    (env.num_envs, env.num_actions), device=env.device, dtype=torch.float32
                )

            policy = _zero
        elif fw == "rsl_rl":
            from rsl_rl.runners import OnPolicyRunner

            assert args.checkpoint is not None
            if "train" not in cfg or not isinstance(cfg["train"], dict):
                raise RuntimeError(
                    f"checkpoint config {args.checkpoint.parent / 'config.yaml'} missing saved 'train' section"
                )
            runner = OnPolicyRunner(
                RslRlVecEnvWrapper(env), cfg["train"], log_dir=None, device=args.device
            )
            loaded = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
            runner.alg.load(loaded, None, strict=True)
            policy = rsl_rl_inference_policy(
                runner.get_inference_policy(device=args.device), stochastic_output=False
            )
        else:
            assert args.checkpoint is not None
            model, vec_stats, _ = validate_and_load_sb3_checkpoint(
                args.checkpoint, env=None, device=args.device
            )
            policy = sb3_inference_policy(
                model, device=args.device, vec_normalize=vec_stats, deterministic=True
            )

        summary, _rows = evaluate_env(env, policy, episodes=args.episodes, seed=args.seed)
    finally:
        env.close()

    ok = True
    if args.min_success_rate is not None and summary["success_rate"] < args.min_success_rate:
        ok = False
    if summary["press_mm"]["max"] > args.max_press_mm:
        ok = False
    summary["passed"] = ok
    summary["noslip_mode"] = noslip_mode
    summary["servo_lag"] = lag_mode
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
