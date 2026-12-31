# Basic Simulation Examples (`examples/basics`)

[English](README.md) | [中文](README_zh.md)

Algorithmic xArm 6 simulation demos migrated from `ufactory_mujoco`. All scripts run in simulation only and require no extra hardware or RL dependencies. Add `--headless` to print metrics without opening a viewer window.

| Module | What it shows | Options |
| :--- | :--- | :--- |
| `cartesian_ik` | Straight line and X–Z circle tracked via DLS inverse kinematics | `--headless` |
| `trajectory_planning` | Quintic PTP, C2 multi-waypoint spline vs stop-and-go, Cartesian SLERP line, feedforward torques | `--headless`, `--speed` |
| `kinematics` | FK check, analytic vs finite-difference Jacobian, velocity IK, manipulability & singularity check | `--headless` |
| `joint_obstacle_avoidance` | Bare-arm joint-space RRT-Connect detour around a pillar and overhead board (`scene_obstacles.xml`) | `--headless`, `--seed`, `--safety-margin`, `--target-clearance`, `--step`, `--max-iter` |

> For carrying a grasped block around a table-mounted cylinder with Gripper G2, see [`examples/obstacle_avoidance`](../obstacle_avoidance/README.md).

## Usage

```bash
python -m examples.basics.cartesian_ik --headless
python -m examples.basics.trajectory_planning --headless
python -m examples.basics.kinematics --headless
python -m examples.basics.joint_obstacle_avoidance --headless --seed 3 --safety-margin 0.01
```
