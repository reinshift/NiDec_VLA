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

训练采用 FluxVLA 的 PI0.5，支持全参、LoRA 和仅动作专家微调。数据、基础权重及训练参数见 [configs/fluxvla/transfer.yaml](configs/fluxvla/transfer.yaml)。[FluxVLA 安装说明](https://github.com/FluxVLA/FluxVLA/blob/main/README.md) · [分段训练接口](https://github.com/FluxVLA/FluxVLA/blob/main/docs/subtask_training.md)

<details>
<summary>环境、基础权重和训练检查</summary>

```bash
git submodule update --init thirdparty/FluxVLA
conda activate /data/robot/envs/fluxvla
python -m pip install 'swanlab[dashboard]==0.10.7'
swanlab login # 首次登录时执行

# 已有 pi05_base 权重可跳过下载
hf download limxdynamics/FluxVLAEngine --include 'pi05_base/*' \
  --local-dir /mnt/data4t/limx-agent-lerobot/checkpoints/pi0.5

scripts/train_fluxvla --mode full --check
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  scripts/train_fluxvla --mode full --name transfer-smoke --smoke
```

`checkpoint_dir` 指向包含 `model.safetensors` 和 tokenizer 文件的目录。`--check` 检查数据与配置，`--smoke` 运行 10 步训练。[PI0.5 基础权重](https://huggingface.co/limxdynamics/FluxVLAEngine/tree/main/pi05_base)

</details>

全参训练使用双卡 FSDP、BF16，默认训练 30,000 步，每 5,000 步保存 checkpoint。

```bash
conda activate /data/robot/envs/fluxvla
CUDA_VISIBLE_DEVICES=0,1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python -u scripts/train_fluxvla --mode full --name tote-pi05-full-30k
```

`--mode` 可选 `full`、`lora`、`expert`，`--dataset` 可指定其他 LeRobot v3 数据集。训练使用双臂与夹具的 16 维状态和动作，按回合 9:1 划分训练集和验证集，含暂停的数据按标注截断动作窗口。默认每 1,000 步从每个验证回合取 4 个固定窗口计算 `val_loss`，使用训练集归一化参数。

训练产物保存在 `results/fluxvla/<训练名称>/`，权重与优化器 checkpoint 保存在 `/mnt/data4t/NiDec_VLA/checkpoints/<训练名称>/`。

SwanLab 默认在线记录 `loss`、`grad_norm`、`learning_rate` 和 `val_loss`，复用本机登录状态。网络异常时保存离线日志，可在恢复连接后同步。

```bash
swanlab sync "results/fluxvla/swanlab/<run目录>"
```

### 5. 任务部署
