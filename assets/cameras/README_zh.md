# 相机支架与相机模型（上游资产引用）

本目录通过相对软链接直接复用兄弟仓库 `../ufactory_mujoco/ufactory_mujoco/models/` 中的 UFACTORY 相机支架与深度相机原子 MJCF 资产，不在本仓库重复拷贝二进制网格。

## 包含原子模型

| 入口目录 | 内容 | 预览场景 |
| :--- | :--- | :--- |
| `camera_stand/` | UFACTORY 标准相机支架（厚 `3 mm`，质量 `48 g`） | `camera_stand/scene.xml` |
| `d435/` | Intel RealSense D435/D435i 相机（`75 g`） | `d435/scene.xml` |
| `gemini_305/` | Orbbec Gemini 305 相机（`68 g`） | `gemini_305/scene.xml` |
| `d405/` | Intel RealSense D405 相机（`58 g`） | `d405/scene.xml` |
| `zed_x_nano/` | Stereolabs ZED X Nano 相机（`75 g`） | `zed_x_nano/scene.xml` |

支架与相机组合体（`camera_stand_with_<cam>`）及整机组合体（`xarm6_with_gripper_and_<cam>`）由上游 `ufactory_mujoco.compose`（`MjSpec.attach`）在运行时动态组装。

## 模型约定

- **网格分层**：视觉网格位于 `group="2"`（仿真窗口默认可见），碰撞几何位于 `group="3"`（默认隐藏，参与碰撞检查），安装参考点位于 `group="4"`。
- **物理与几何**：支架与相机实体包含实测质量与惯量并固连在 `link6`；带支架的整机模型中 `xarm_gripper_base_link` 沿法兰 `+Z` 偏移 `+3 mm` 以匹配真实支架厚度。
- **示例联动**：在各示例的 `config.yaml` 中配置 `camera.type` 与 `camera.model`（或命令行传 `--camera-type` / `--camera-model`），`common.camera_models.resolve_task_scene` 将自动组合并缓存对应的支架与相机模型。
