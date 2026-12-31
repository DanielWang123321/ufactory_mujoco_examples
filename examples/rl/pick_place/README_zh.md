# MuJoCo Pick & Place v5 RL 示例

[English](README.md) | [中文](README_zh.md)

`xarm6 + gripper_g2` 桌面抓放任务，严格对齐 `ufactory_genesis_examples` Pick-Place v5 契约（`70` 维观测 / `4` 维末端增量 + G2 开口增量动作 / `link6` 法兰参考 / 50 Hz 控制 / `5×2 = 10` 物理子步 / 4 路原生 `mjSENS_CONTACT` 接触力传感器）。

## 常用命令

```bash
# 1. 脚本专家物理闭环验证（64 回合，primalnoslip）
python -m examples.rl.pick_place.evaluate --expert -B 32 --episodes 64 --seed 17000 --noslip-mode primal

# 2. RSL-RL 训练 + 评估
python -m examples.rl.pick_place.train --framework rsl_rl -B 256 --max-iterations 100 --noslip-mode primal --servo-lag off --log-dir outputs/rl/pp_rsl

# 3. SB3 PPO + 无 pickle JSON VecNormalize
python -m examples.rl.pick_place.train --framework sb3 --vec-normalize -B 256 --max-iterations 100 --noslip-mode primal --log-dir outputs/rl/pp_sb3

# 4. 独立加载校验（自动验证 SHA-256 manifest 与 JSON VecNormalize）
python -m examples.rl.pick_place.evaluate --checkpoint outputs/rl/pp_sb3/model_99.zip --episodes 64 --seed 17000
```
