# 调度箱跨工位搬运场景

在 Isaac Sim 5.1 打开 [workcell.usda](workcell.usda)。场景包含上色的 DAM、两侧 D405、可驱动的调度箱夹具、两个四层架、四个空箱、四面碰撞墙和顶棚。房间净尺寸为 9.60 × 6.60 × 3.20 m。四层架、周转箱和机器人均通过相对路径引用项目中的资产。

A 工位第三层中间的箱子是唯一搬运目标。A 工位第二层的三个箱子是背景库存。B 工位第三层中间留空，目标姿态记录在 `/World/Stations/Target/DropSlot`。工作站底盘停靠点与货架前缘相距约 0.625 m。标识、墙面分板、地坪和停靠通道均按仿真尺寸布置。地坪与工作台贴图来自 Embodi_Forge-standalone 的 factory grasp 车间。

## 导航

[map.yaml](map.yaml) 引用同目录的 [map.pgm](map.pgm)。地图跟 USD 使用相同的世界 XY，分辨率 0.05 m，原点是房间西南角 `(-4.80, -3.30)`，地图轴与场景轴一致。地图记录墙、货架、设备和护栏占地，地面涂线不占格。工位坐标记录在 `/World/Navigation`，坐标单位 m，偏航角从 +X 朝 +Y 为正。各点以 DAM 本体根部为定位参考。

| 航点 | X | Y | 偏航角 |
| --- | ---: | ---: | ---: |
| Start | −3.15 | −0.62 | +90° |
| SourceStaging | −3.15 | 0.82 | +90° |
| SourceDock | −3.15 | 1.30 | +90° |
| AisleWest | −3.15 | 0.10 | 0° |
| AisleEast | 3.20 | 0.10 | −90° |
| TargetStaging | 3.20 | −0.82 | −90° |
| TargetDock | 3.20 | −1.30 | −90° |

参考流程是接近 A 架、对接取箱、退回通道、沿通道穿行、对接 B 架、放到目标位。工位之间的参考路线约 8.95 m。场景内 `task:robot`、`task:payload`、`task:sourceRack`、`task:targetRack` 和 `task:dropSlot` 指向实际 Prim。

在 CPU PhysX 中用 DAM 四轮转向驱动实跑了从出生点到 A 架、退回、转弯和停靠 B 架的空载路线。箱体在 A 架层板上通过静置检查。自主取放轨迹、带箱实跑和 ROS 导航栈接入属于后续控制工作。
