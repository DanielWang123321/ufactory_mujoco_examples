# 强化学习示例 (`examples/rl`)

[English](README.md) | [中文](README_zh.md)

从 `ufactory_mujoco` 迁入的批量 CPU MuJoCo 强化学习环境、框架无关适配层与任务示例。

## 安装

先按平台预装 `torch>=2.8`（Python 3.14 需 `>=2.9`），再安装 `[rl]` 可选依赖：

```bash
pip install "torch>=2.8"
pip install -e ".[rl,dev]"
```

训练日志、检查点（`.pt` / `.zip`）、清单与 JSON 评估结果默认输出至 `outputs/rl/`（已在 `.gitignore` 中忽略）。

## 目录说明

| 目录 | 内容 |
| :--- | :--- |
| `core/` | 基于 `mujoco.rollout` 的批量仿真引擎（`batched_mujoco.py`）与向量化解析雅可比 DLS 逆解（`batched_ik.py`） |
| `training/` | `BatchedEnvProtocol`、`RslRlVecEnvWrapper`、`Sb3VecEnvWrapper`（含无 pickle 的 JSON `VecNormalize`）、SHA-256 `CheckpointManifest` 及任务配置与评估工具 |
| [`reach/`](reach/README_zh.md) | 五款裸臂（`lite6`、`xarm5`、`xarm6`、`xarm7`、`uf850`）Reach v3 任务（`< 5 mm` 成功判定） |
| [`pick_place/`](pick_place/README_zh.md) | `xarm6 + gripper_g2` 桌面抓放 Pick & Place v5（`70` 维观测 / `4` 维动作、脚本专家、RSL-RL / SB3） |

## 快速验证

```bash
pytest tests/rl -q
python -m examples.rl.pick_place.evaluate --expert -B 8 --episodes 8 --seed 17000
```
