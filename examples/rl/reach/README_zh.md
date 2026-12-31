# MuJoCo Reach v3 RL 示例

[English](README.md) | [中文](README_zh.md)

五款裸臂（`lite6`、`xarm5`、`xarm6`、`xarm7`、`uf850`）共享同一 `BatchedEnvProtocol` 契约，支持 **RSL-RL** 与 **Stable-Baselines3（无 pickle 的 JSON `VecNormalize`）**。

## 契约规格（对齐 `ufactory_genesis_examples` Reach v3）

- **观测**：`3 * dof + 6`（`q`, `qd`, `ee_pos`, `target_pos - ee_pos`, `position_command - q`）
- **动作**：`dof` 维归一化关节位置增量（受 `action_scale=0.05` / `action_clip=1.0` / `servo_speed_rad_s=0.5` 限幅 → `max_joint_delta_rad=0.01 rad/step`）
- **频率**：50 Hz 控制（`ctrl_dt=0.02 s`） / 250 Hz 物理（`sim_dt=0.004 s`, `n_phys=5`）
- **成功判定**：`||target_pos - ee_pos|| < 0.005 m`（5 mm）
- **评估口径**：固定 CPU 种子生成器（`seed=17000`, `17001` 各 512 回合）

## 常用命令

```bash
# RSL-RL 训练 + 双盲测
python -m examples.rl.reach.train --robot xarm6 --framework rsl_rl -B 512 --max-iterations 300 --servo-lag off --log-dir outputs/rl/xarm6_rsl

# 启用伺服滞后层（delay_lpf 或原生 mujoco_delay）
python -m examples.rl.reach.train --robot xarm6 --framework rsl_rl -B 512 --max-iterations 300 --servo-lag delay_lpf --log-dir outputs/rl/xarm6_rsl_lpf
python -m examples.rl.reach.train --robot xarm6 --framework rsl_rl -B 512 --max-iterations 300 --servo-lag mujoco_delay --log-dir outputs/rl/xarm6_rsl_mjdelay

# SB3 PPO + 无 pickle JSON VecNormalize
python -m examples.rl.reach.train --robot xarm6 --framework sb3 --vec-normalize -B 512 --max-iterations 300 --log-dir outputs/rl/xarm6_sb3

# 启用 C31 电流碰撞监测（自动切至 subtick_ff 逐子步前馈路径）
python -m examples.rl.reach.train --robot xarm6 --framework rsl_rl -B 64 --gravity-mode subtick_ff --collision-sensitivity 3 --log-dir outputs/rl/xarm6_c31

# 独立加载与盲测评估（强制校验 SHA-256 manifest）
python -m examples.rl.reach.evaluate --checkpoint outputs/rl/xarm6_sb3/model_299.zip --episodes 512 --seed 17000 17001 --min-success-rate 0.98
```
