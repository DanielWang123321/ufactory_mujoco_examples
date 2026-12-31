# Reinforcement-Learning Examples (`examples/rl`)

[English](README.md) | [中文](README_zh.md)

Batched CPU MuJoCo reinforcement-learning environments, framework-agnostic adapters, and tasks migrated from `ufactory_mujoco`.

## Installation

Pre-install `torch>=2.8` matching your platform (Python 3.14 requires `>=2.9`), then install the optional RL dependencies:

```bash
pip install "torch>=2.8"
pip install -e ".[rl,dev]"
```

Training logs, checkpoints (`.pt` / `.zip`), manifests, and JSON evaluation outputs are written to `outputs/rl/` (ignored by Git).

## Layout

| Directory | Contents |
| :--- | :--- |
| `core/` | Batched `mujoco.rollout` simulator (`batched_mujoco.py`) and vectorized analytic-Jacobian DLS IK (`batched_ik.py`) |
| `training/` | `BatchedEnvProtocol`, `RslRlVecEnvWrapper`, `Sb3VecEnvWrapper` with pickle-free JSON `VecNormalize`, SHA-256 `CheckpointManifest`, and task configs/evaluation |
| [`reach/`](reach/README.md) | Bare-arm Reach v3 across `lite6`, `xarm5`, `xarm6`, `xarm7`, and `uf850` (`< 5 mm` success) |
| [`pick_place/`](pick_place/README.md) | Tabletop `xarm6 + gripper_g2` Pick & Place v5 (`70D` obs / `4D` action, scripted expert, RSL-RL / SB3) |

## Quick Checks

```bash
pytest tests/rl -q
python -m examples.rl.pick_place.evaluate --expert -B 8 --episodes 8 --seed 17000
```
