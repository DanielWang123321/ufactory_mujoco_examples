# MuJoCo Reach v3 RL Example

[English](README.md) | [中文](README_zh.md)

Five bare arms (`lite6`, `xarm5`, `xarm6`, `xarm7`, `uf850`) share a single `BatchedEnvProtocol` contract, supporting **RSL-RL** and **Stable-Baselines3 (pickle-free JSON `VecNormalize`)**.

## Contract (aligned with `ufactory_genesis_examples` Reach v3)

- **Observation**: `3 * dof + 6` (`q`, `qd`, `ee_pos`, `target_pos - ee_pos`, `position_command - q`)
- **Action**: `dof`-D normalized joint position delta (`action_scale=0.05`, `action_clip=1.0`, `servo_speed_rad_s=0.5` → `max_joint_delta_rad=0.01 rad/step`)
- **Rate**: 50 Hz control (`ctrl_dt=0.02 s`) / 250 Hz physics (`sim_dt=0.004 s`, `n_phys=5`)
- **Success**: `||target_pos - ee_pos|| < 0.005 m` (5 mm)
- **Evaluation**: fixed CPU seed generator (`seed=17000`, `17001`, 512 episodes each)

## Common Commands

```bash
# RSL-RL training + blind evaluation
python -m examples.rl.reach.train --robot xarm6 --framework rsl_rl -B 512 --max-iterations 300 --servo-lag off --log-dir outputs/rl/xarm6_rsl

# Enable servo lag (delay_lpf or native mujoco_delay)
python -m examples.rl.reach.train --robot xarm6 --framework rsl_rl -B 512 --max-iterations 300 --servo-lag delay_lpf --log-dir outputs/rl/xarm6_rsl_lpf
python -m examples.rl.reach.train --robot xarm6 --framework rsl_rl -B 512 --max-iterations 300 --servo-lag mujoco_delay --log-dir outputs/rl/xarm6_rsl_mjdelay

# SB3 PPO + pickle-free JSON VecNormalize
python -m examples.rl.reach.train --robot xarm6 --framework sb3 --vec-normalize -B 512 --max-iterations 300 --log-dir outputs/rl/xarm6_sb3

# Enable C31 current collision monitoring (auto-switches to subtick_ff path)
python -m examples.rl.reach.train --robot xarm6 --framework rsl_rl -B 64 --gravity-mode subtick_ff --collision-sensitivity 3 --log-dir outputs/rl/xarm6_c31

# Standalone reload & blind evaluation (verifies SHA-256 manifest)
python -m examples.rl.reach.evaluate --checkpoint outputs/rl/xarm6_sb3/model_299.zip --episodes 512 --seed 17000 17001 --min-success-rate 0.98
```
