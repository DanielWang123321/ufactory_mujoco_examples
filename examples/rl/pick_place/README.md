# MuJoCo Pick & Place v5 RL Example

[English](README.md) | [中文](README_zh.md)

Tabletop `xarm6 + gripper_g2` pick-and-place task aligned with the `ufactory_genesis_examples` Pick-Place v5 contract (`70`-D observation, `4`-D flange delta + G2 gap delta action, `link6` flange reference, 50 Hz control / `5×2 = 10` physics substeps, 4 native `mjSENS_CONTACT` sensors).

## Common Commands

```bash
# 1. Scripted expert physics closed-loop check (64 episodes, primalnoslip)
python -m examples.rl.pick_place.evaluate --expert -B 32 --episodes 64 --seed 17000 --noslip-mode primal

# 2. RSL-RL training + evaluation
python -m examples.rl.pick_place.train --framework rsl_rl -B 256 --max-iterations 100 --noslip-mode primal --servo-lag off --log-dir outputs/rl/pp_rsl

# 3. SB3 PPO + pickle-free JSON VecNormalize
python -m examples.rl.pick_place.train --framework sb3 --vec-normalize -B 256 --max-iterations 100 --noslip-mode primal --log-dir outputs/rl/pp_sb3

# 4. Standalone reload & evaluation (verifies SHA-256 manifest and JSON VecNormalize)
python -m examples.rl.pick_place.evaluate --checkpoint outputs/rl/pp_sb3/model_99.zip --episodes 64 --seed 17000
```
