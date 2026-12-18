# 调度箱周转训练平台

<p align="center"><img src="assets/figs/workcell-cover.jpg" alt="厂房搬运仿真中的 DAM 机器人与取放箱工位" width="300"></p>

针对厂房搬运调度箱任务，开发仿真环境搭建、VR 数据采集、模型训练部署、任务评估全流程，机器人本体采用逐迹动力 Tron2 双臂移动版。

## 项目架构

## 快速开始

### 1. 环境配置

### 2. 场景加载

### 3. 数据采集

#### VR 数采

VR 设备以 PICO 为例，电脑和 PICO 连接同一局域网，在 PICO 的 XRoboToolkit 中连接电脑，开启 **Controller** 和 **Send**，同时在项目根目录启动如下脚本。

```bash
conda activate leisaac # 激活虚拟环境
bash scripts/start_xrobotoolkit.sh # 启动 XRoboToolkit sdk 服务
python -m teleop --config configs/teleop.yaml
```

Isaac Sim 打开厂房场景，**Robot Cameras** 窗口自动停靠在主视口下方，显示启用的相机。控制映射、速度、相机分辨率和输出目录等内容可在 [configs/teleop.yaml](configs/teleop.yaml)修改。

| 输入 | 操作 |
| --- | --- |
| 双侧 Grip | 按当前手柄和夹具位姿标定并接管 |
| 左、右扳机 | 分别切换左右夹具开合 |
| 左摇杆纵向 | 底盘前进和后退 |
| 右摇杆横向、纵向 | 底盘转向、升降 |
| X、A | 锁定或解锁左、右臂。锁定期间暂停录制，解锁后重新标定该侧 |
| B | 接管后开始录制。录制中再按 B 取消回合并复位 |
| Y | 保存当前成功回合并复位 |
| Ctrl+C | 退出，清理未保存的回合 |

录制保存在 `results/recordings/<会话>/episode_*/`。每个回合包含 ROS 2 CDR MCAP、`metadata.yaml` 和 `simulation.json`。已启用的相机图像、机器人状态和命令按仿真步对齐。采样频率以仿真时间为准，实际每秒写入帧数取决于渲染负载。线性夹具行程以米记录在 `/clamp/*`，百分比开度另记在 `/gripper_*`。转换为 LeRobot v3 时读取 `nidec.transfer.ros2.v1` 清单，并在转换阶段追加语言指令。

<details>
<summary>PICO 连通性与 MCAP 录制验证</summary>

```bash
# 仅检查 PICO 是否已有实时输入数据
python -m teleop --probe-pico

# 使用 GPU 无头渲染并录制 30 帧，用于相机与 MCAP 验证
python -m teleop --smoke-frames 30 --output results/recordings/smoke
```

</details>

#### 自动脚本数采

随机采样第二层箱子位置和底盘初始位姿，通过 IK 与关节空间规划生成双臂抓取轨迹。仅保存通过 5 秒稳定悬停验证的样本，MCAP 录制范围为 `pregrasp` 到 `lift` 结束，参数见 [configs/auto_grasp.yaml](configs/auto_grasp.yaml)。

```bash
conda activate leisaac
python scripts/auto_grasp --episodes 10 --max-attempts 10 --seed 42 --no-video
```

`--episodes` 为目标成功回合数，`--max-attempts` 为最大尝试次数（默认每个目标回合 4 次），`--seed` 控制随机采样，`--no-video` 跳过第三人称预览视频。结果保存在 `results/recordings/auto_grasp/`，每次运行生成 `batch_summary.json` 统计成功率。

<details>
<summary>单条预览与 Rerun 查看</summary>

```bash
# 打开 Isaac Sim 窗口，并生成一条抓取预览视频
python scripts/auto_grasp --episodes 1 --gui

# 使用 standalone 的 Rerun 0.45.0 直接查看 MCAP
session="results/recordings/auto_grasp/<会话目录>"
../Embodi_Forge-standalone/external/rerun/rerun --new "$session"/episode_*/*.mcap
```

</details>

#### MCAP 转 LeRobot v3

```bash
conda activate leisaac
scripts/mcap2lerobot \
  --input "results/recordings/<会话目录>" \
  --output results/datasets/move_the_tote_from_rack_a_to_rack_b/claw_v3_sim_1 \
  --instruction 'Move the tote from rack A to rack B.'
```

`--input` 可接收一个或多个 MCAP 文件或录制目录，`--output` 指向新建的数据集目录。导出时，**语言指令必填**。

### 4. 模型训练

在项目根目录检出并安装 FluxVLA。训练使用独立的 `fluxvla` 环境。按上游安装说明选择适合显卡的 PyTorch 和 CUDA 版本。源码需要支持 LeRobot v3 的 `instruction_source` 和分段动作窗口。 [FluxVLA 安装说明](https://github.com/FluxVLA/FluxVLA/blob/main/README.md) · [分段训练接口](https://github.com/FluxVLA/FluxVLA/blob/main/docs/subtask_training.md)

```bash
git submodule update --init thirdparty/FluxVLA
```

在 [训练配置](configs/fluxvla/transfer.yaml) 设置数据、权重目录和训练参数。已有 PyTorch PI0.5 权重时，将 `checkpoint_dir` 指向同时包含 `model.safetensors` 和 tokenizer 文件的目录。需要下载时可使用 FluxVLA 发布的 `pi05_base`。 [PI0.5 基础权重](https://huggingface.co/limxdynamics/FluxVLAEngine/tree/main/pi05_base)

<details>
<summary>下载基础权重并检查训练配置</summary>

```bash
conda activate fluxvla
hf download limxdynamics/FluxVLAEngine --include 'pi05_base/*' \
  --local-dir results/fluxvla/weights
scripts/train_fluxvla --check
```

</details>

```bash
conda activate fluxvla
scripts/train_fluxvla --name transfer-smoke
```

`--check` 可在 `leisaac` 环境中运行。它检查三路视频、语言指令和 21 维动作布局。`--dataset` 可临时指定其他本地数据集。默认配置用于 100 步短跑，训练配置、统计和权重写入 `results/fluxvla/<训练名称>/`。如果录制含暂停，训练会在运行目录内生成只改元数据的数据集视图，保留原语言指令，并在暂停处截断动作窗口。正式训练请将 `dataset_root` 指向按原始回合划分好的训练集。

### 5. 任务部署
