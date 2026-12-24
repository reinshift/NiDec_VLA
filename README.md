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

随机采样第二层箱子位置和底盘初始位姿，通过 IK 与关节空间规划生成双臂抓取轨迹，参数见 [configs/auto_grasp.yaml](configs/auto_grasp.yaml)。

```bash
conda activate leisaac
python scripts/auto_grasp --episodes 10 --max-attempts 10 --seed 42 --no-video
```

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

#### 监督微调

在 [transfer.yaml](configs/fluxvla/transfer.yaml) 中设置数据集、基础权重、输出目录和训练参数。环境配置见 [FluxVLA 安装说明](https://github.com/FluxVLA/FluxVLA/blob/main/README.md)。

```bash
python scripts/train_fluxvla --check
python scripts/train_fluxvla --mode full
```

`--mode` 支持全参微调（`full`）、LoRA（`lora`）和仅微调动作专家（`expert`）。可用 `--dataset` 指定 LeRobot v3 数据集，用 `--smoke` 做短训练测试。

训练集和验证集按回合划分，共用训练集的归一化统计量。验证频率和采样数量见 `evaluation`。训练产物和检查点分别保存在 `output_root` 和 `checkpoint_output_root` 指定的目录。

SwanLab 记录 `loss`、`grad_norm`、`learning_rate` 和 `val_loss`。首次使用时运行 `swanlab login`，离线日志可用 `swanlab sync "<日志目录>"` 同步。

#### 强化学习

在 [rl.yaml](configs/fluxvla/rl.yaml) 中配置基座权重、示范数据和仿真环境。首次使用时运行 `python scripts/train_rlinf --prepare-demos` 准备示范池。

```bash
python scripts/train_rlinf --check
python scripts/train_rlinf --study "results/rlinf/<实验目录>" \
  --seed <采集起始种子> --dev-seed <验证起始种子> --rounds <轮数>
```

[训练脚本](scripts/train_rlinf)使用互不重叠的采集和验证起点，按任务成败与耗时计算回报。每轮累积自主轨迹，从固定基座重新训练，保留验证回报最高和末轮权重。

### 5. 任务部署

在 [deployment.yaml](configs/deployment.yaml) 中设置训练目录 `policy.run_dir` 和权重文件 `policy.checkpoint`。分别在 FluxVLA 和 Isaac Sim 环境中启动服务端和客户端。

```bash
# 终端 1，启动策略服务
python -m deployment.server

# 终端 2，执行仿真抓取
python -m deployment.simulation
```

服务端读取训练时的模型配置和归一化统计量。客户端每次执行 `client.execute_steps` 步动作后重新获取观测，结果保存在 `simulation.output_dir` 指定的目录。
