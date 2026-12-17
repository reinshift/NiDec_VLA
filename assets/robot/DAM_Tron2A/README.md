# DAM Tron2A 调度箱夹具

[dam_dispatch.usda](dam_dispatch.usda) 是可作为 Reference 加入 Isaac Sim 5.1 的机器人资产，默认 Prim 是 `/DAM_Tron2A`。它引用从 Embodi_Forge-standalone 复制的 [DAM 本体 USD](usd/robot.usd)，并在左右腕部原有固定关节上安装 STEP 夹具。[配色层](usd/dam_colored.usda) 由 standalone 的 `author_appearance` 生成。机器人资产、配色、夹具和相机几何使用相对路径。

[厂房搬运场景](../../scene/dispatch_transfer/workcell.usda) 中的 `LeftWristCamera` 和 `RightWristCamera` 随各自腕部移动，视线朝向固定指与活动夹板之间。[D405 外壳](attachments/wrist_d405.usdc) 来自 standalone，通过新相机座安装，外壳与光学帧沿用 standalone 的相对变换。镜头视场沿用 DAM 原先 640 × 480 裁切配置，新相机座位置和腕部外参按夹具仿真几何设计。

## 安装和驱动

腕部转接座由直径 58 mm、厚 8.5 mm 的法兰、偏置块和固定板座组成。固定指、导轨、活动夹板和执行器外壳来自项目中的 `尼得科.stp`。两侧为独立的线性位置驱动，行程均为 13.5 mm，闭合方向沿夹具局部负 Z。固定指和活动夹板采用简化碰撞体。质量、摩擦和驱动参数是仿真估值，实物孔位、承载、相机外参和执行器行程仍需实测。

STEP 零件 `#450180` 和 `#450152` 是左右镜像托架，按初版位置装配时和 DAM 的 `wrist_roll` 外壳相交。原托架保留在夹具几何库中，机器人装配停用这两件并启用新相机座。STEP 中标为 D405 的零件与托架分开布置，托架的原设计用途待确认。

| 关节 | 打开 | 闭合 | 控制模式 |
| --- | ---: | ---: | --- |
| `dispatch_clamp_L_Joint` | 0 m | 0.0135 m | Linear Drive |
| `dispatch_clamp_R_Joint` | 0 m | 0.0135 m | Linear Drive |

在搬运场景按 **Play** 后，可在对应关节的 **Drive → Linear → Target Position** 设置目标。夹具已转换为 [USD 几何资产](dispatch_fixture_geometry.usdc)。

在 Isaac Sim 5.1 CPU PhysX 中已验证双侧独立开合。另用固定台架将两组夹具预对准箱沿，验证闭合、移除底部支撑、开爪及撤离后的释放。
