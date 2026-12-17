# NiDec VLA

Isaac Sim 5.1 周转箱搬运仿真资产。

- 在 Isaac Sim 中打开 [厂房搬运场景](assets/scene/transfer/workcell.usda)。两座四层架和周转箱的 USD 位于场景的 `props` 目录。[工位和地图说明](assets/scene/transfer/README.md)
- [DAM 机器人入口](assets/robot/DAM_Tron2A/robot/robot.usda) 可作为 Reference 加载，默认 Prim 为 `/DAM_Tron2A`。本体几何、配色、物理和机器人配置位于 `robot/layers`。
- [左右夹具](assets/robot/DAM_Tron2A/attachments/gripper.usdc) 和 [D405 外壳](assets/robot/DAM_Tron2A/attachments/wrist_d405.usdc) 位于 `attachments`。

场景与资产之间使用相对路径。移动项目时请保留 `assets/robot` 和 `assets/scene` 的目录层级。

## 夹具和相机

左右腕部通过转接座安装 STEP 夹具。两侧关节 `dispatch_clamp_L_Joint` 和 `dispatch_clamp_R_Joint` 各自采用线性位置驱动，目标位置 0 m 为打开，0.0135 m 为闭合。在场景按 **Play** 后，可在关节属性 **Drive → Linear → Target Position** 设置。

`LeftWristCamera` 和 `RightWristCamera` 随腕部移动，使用 640 × 480 裁切配置，朝向固定指与活动夹板之间。D405 外壳来自 Embodi_Forge-standalone。仿真使用重新设计的相机座，原 STEP 左右镜像托架 `#450180` 和 `#450152` 的设计用途待确认。夹具质量、摩擦、驱动参数和相机外参采用仿真估值。
