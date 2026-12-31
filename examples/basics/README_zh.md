# 基础仿真示例 (`examples/basics`)

[English](README.md) | [中文](README_zh.md)

从 `ufactory_mujoco` 迁入的 xArm 6 算法级基础仿真演示。全部脚本仅在仿真中运行，无需额外硬件或 RL 依赖；加 `--headless` 可无视窗运行并打印指标。

| 模块 | 演示内容 | 主要参数 |
| :--- | :--- | :--- |
| `cartesian_ik` | 基于阻尼最小二乘（DLS）逆解的直线与 X–Z 平面圆轨迹跟踪 | `--headless` |
| `trajectory_planning` | 五次 PTP、C2 多路点样条与停走对比、笛卡尔 SLERP 直线、前馈力矩 | `--headless`、`--speed` |
| `kinematics` | 正运动学校验、解析雅可比与有限差分对比、速度级逆解、可操作度与奇异点检查 | `--headless` |
| `joint_obstacle_avoidance` | 裸臂关节空间 RRT-Connect 绕过立柱与上方横板（使用上游 `scene_obstacles.xml`） | `--headless`、`--seed`、`--safety-margin`、`--target-clearance`、`--step`、`--max-iter` |

> 若需查看使用 Gripper G2 抓取方块并携物绕过桌面圆柱的任务级示例，见 [`examples/obstacle_avoidance`](../obstacle_avoidance/README_zh.md)。

## 运行

```bash
python -m examples.basics.cartesian_ik --headless
python -m examples.basics.trajectory_planning --headless
python -m examples.basics.kinematics --headless
python -m examples.basics.joint_obstacle_avoidance --headless --seed 3 --safety-margin 0.01
```
