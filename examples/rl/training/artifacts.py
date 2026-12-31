# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, UFACTORY Inc.
"""Strict JSON/YAML checkpoint manifests and SHA-256 verification (no pickle)."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .env_protocol import normalize_framework_name


class ArtifactError(ValueError):
    """Raised when a checkpoint manifest or JSON normalization file is invalid."""


def compute_file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sorted_json_sha256(data: Mapping[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if hasattr(value, "item"):
        try:
            value = value.item()
        except (TypeError, ValueError):
            pass
    if isinstance(value, float) and not math.isfinite(value):
        raise ArtifactError(f"manifest contains non-finite float: {value!r}")
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise ArtifactError(f"manifest contains unsupported type: {type(value).__name__}")


@dataclass(frozen=True)
class CheckpointManifest:
    framework: str
    algorithm: str | None
    task: str
    robot: str
    checkpoint_file: str
    checkpoint_sha256: str
    config_sha256: str
    executor_action_contract: str
    vec_normalize_file: str | None
    vec_normalize_sha256: str | None
    servo_lag: dict[str, Any]
    collision_sensitivity: int
    created_at_utc: str
    env_contract: dict[str, Any]


def manifest_path_for(checkpoint_path: str | Path) -> Path:
    ckpt = Path(checkpoint_path)
    return ckpt.with_name(f"{ckpt.stem}.checkpoint_manifest.json")


def write_checkpoint_manifest(
    checkpoint_path: str | Path,
    *,
    framework: str,
    algorithm: str | None,
    task: str,
    robot: str,
    config: Mapping[str, Any],
    executor_action_contract: str,
    vec_normalize_path: str | Path | None = None,
    servo_lag: Mapping[str, Any] | None = None,
    collision_sensitivity: int = 0,
    env_contract: Mapping[str, Any] | None = None,
) -> Path:
    ckpt = Path(checkpoint_path)
    if not ckpt.is_file():
        raise ArtifactError(f"checkpoint file does not exist: {ckpt}")
    fw = normalize_framework_name(framework)
    vec_file: str | None = None
    vec_sha: str | None = None
    if vec_normalize_path is not None:
        vec_p = Path(vec_normalize_path)
        if not vec_p.is_file():
            raise ArtifactError(f"VecNormalize stats file does not exist: {vec_p}")
        vec_file = vec_p.name
        vec_sha = compute_file_sha256(vec_p)
    manifest = CheckpointManifest(
        framework=fw,
        algorithm=None if algorithm is None else str(algorithm).strip().upper(),
        task=str(task),
        robot=str(robot),
        checkpoint_file=ckpt.name,
        checkpoint_sha256=compute_file_sha256(ckpt),
        config_sha256=sorted_json_sha256(_plain(config)),
        executor_action_contract=str(executor_action_contract),
        vec_normalize_file=vec_file,
        vec_normalize_sha256=vec_sha,
        servo_lag=_plain(dict(servo_lag or {"mode": "off"})),
        collision_sensitivity=int(collision_sensitivity),
        created_at_utc=datetime.now(UTC).isoformat(),
        env_contract=_plain(dict(env_contract or {})),
    )
    target = manifest_path_for(ckpt)
    target.write_text(
        json.dumps(asdict(manifest), indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return target


def load_checkpoint_manifest(
    checkpoint_path: str | Path, *, verify_hashes: bool = True
) -> CheckpointManifest:
    ckpt = Path(checkpoint_path)
    mpath = manifest_path_for(ckpt)
    try:
        raw = json.loads(mpath.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ArtifactError(f"cannot read checkpoint manifest {mpath}: {exc}") from exc
    required = {
        "framework",
        "task",
        "robot",
        "checkpoint_file",
        "checkpoint_sha256",
        "config_sha256",
        "executor_action_contract",
        "created_at_utc",
    }
    if not isinstance(raw, dict) or not required.issubset(raw):
        raise ArtifactError(f"invalid checkpoint manifest in {mpath}")
    manifest = CheckpointManifest(
        framework=normalize_framework_name(raw["framework"]),
        algorithm=raw.get("algorithm"),
        task=str(raw["task"]),
        robot=str(raw["robot"]),
        checkpoint_file=str(raw["checkpoint_file"]),
        checkpoint_sha256=str(raw["checkpoint_sha256"]),
        config_sha256=str(raw["config_sha256"]),
        executor_action_contract=str(raw["executor_action_contract"]),
        vec_normalize_file=raw.get("vec_normalize_file"),
        vec_normalize_sha256=raw.get("vec_normalize_sha256"),
        servo_lag=dict(raw.get("servo_lag") or {}),
        collision_sensitivity=int(raw.get("collision_sensitivity", 0)),
        created_at_utc=str(raw["created_at_utc"]),
        env_contract=dict(raw.get("env_contract") or {}),
    )
    if verify_hashes:
        if not ckpt.is_file() or compute_file_sha256(ckpt) != manifest.checkpoint_sha256:
            raise ArtifactError(f"checkpoint SHA-256 mismatch for {ckpt}")
        if manifest.vec_normalize_file is not None:
            vec_p = ckpt.parent / manifest.vec_normalize_file
            if not vec_p.is_file() or compute_file_sha256(vec_p) != manifest.vec_normalize_sha256:
                raise ArtifactError(f"VecNormalize SHA-256 mismatch for {vec_p}")
    return manifest


def load_and_verify_checkpoint_config(
    checkpoint_path: str | Path,
    *,
    expected_task: str | None = None,
    expected_action_contract: str | None = None,
    verify_hashes: bool = True,
) -> tuple[CheckpointManifest, dict[str, Any]]:
    """Load checkpoint manifest + ``config.yaml`` once and verify SHA-256 and task/robot/env contract."""
    import yaml

    ckpt = Path(checkpoint_path)
    manifest = load_checkpoint_manifest(ckpt, verify_hashes=verify_hashes)
    cfg_path = ckpt.parent / "config.yaml"
    try:
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ArtifactError(f"cannot read checkpoint config {cfg_path}: {exc}") from exc
    if not isinstance(cfg, dict):
        raise ArtifactError(f"invalid config payload in {cfg_path}")
    if verify_hashes:
        actual_sha = sorted_json_sha256(_plain(cfg))
        if actual_sha != manifest.config_sha256:
            raise ArtifactError(
                f"config SHA-256 mismatch for {cfg_path}: "
                f"manifest={manifest.config_sha256}, actual={actual_sha}"
            )
    if expected_task is not None and manifest.task != expected_task:
        raise ArtifactError(
            f"checkpoint task mismatch: expected {expected_task!r}, got {manifest.task!r}"
        )
    if cfg.get("task") != manifest.task:
        raise ArtifactError(f"config task {cfg.get('task')!r} != manifest task {manifest.task!r}")
    if cfg.get("robot") != manifest.robot:
        raise ArtifactError(
            f"config robot {cfg.get('robot')!r} != manifest robot {manifest.robot!r}"
        )
    if (
        expected_action_contract is not None
        and manifest.executor_action_contract != expected_action_contract
    ):
        raise ArtifactError(
            f"action contract mismatch: expected {expected_action_contract!r}, "
            f"got {manifest.executor_action_contract!r}"
        )
    if manifest.env_contract:
        env_sha = sorted_json_sha256(_plain(cfg.get("env", {})))
        contract_sha = sorted_json_sha256(_plain(manifest.env_contract))
        if env_sha != contract_sha:
            raise ArtifactError(
                f"config env section does not match manifest env_contract in {cfg_path}"
            )
    return manifest, cfg


def detect_checkpoint_framework(checkpoint_path: str | Path) -> str:
    ckpt = Path(checkpoint_path)
    mpath = manifest_path_for(ckpt)
    if mpath.is_file():
        return load_checkpoint_manifest(ckpt, verify_hashes=False).framework
    suffix = ckpt.suffix.lower()
    if suffix == ".zip":
        return "sb3"
    if suffix == ".pt":
        return "rsl_rl"
    raise ArtifactError(f"cannot infer RL framework for checkpoint {ckpt}")
