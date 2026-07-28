# CV for DC Motor Car — 数字识别

基于 YOLOv5 Nano 的多目标检测项目，完整流程从 K230 采集图像、标注、增强、训练、导出，最终部署到 K230 端侧推理。

在本案例中：
- **检测目标**：数字 1~8（共 8 类）
- **输入分辨率**：320×192（RGB565 采集 → RGB888 送入模型）
- **每帧输出**：0~4 个数字，按画面从左到右排序
- **投票机制**：支持多帧投票采集，统计最高频结果，提升识别稳定性

---

## 硬件与环境

| 阶段 | 平台 | 环境要求 |
|---|---|---|
| 图像采集 | K230 开发板 | CanMV MicroPython, GPIO21 接按键 |
| 标注 | PC | [X-AnyLabeling](https://github.com/CVHub520/X-AnyLabeling) |
| 数据增强 | PC | Python 3.8+, OpenCV, NumPy |
| 训练 | PC GPU | PyTorch, [YOLOv5](https://github.com/ultralytics/yolov5) |
| 导出 ONNX | PC | PyTorch, ONNX |
| 编译 kmodel | PC | [nncase-2.9.0 + nncase_kpu-2.9.0](https://github.com/kendryte/nncase/releases#release-v2.9.0) |
| 推理 | K230 开发板 | CanMV MicroPython, nncase_runtime |

---

## 步骤一：K230 拍摄数据集

将 `tools/get_data.py` 部署到 K230，通过按键逐帧采集数字图像。

**参考配置：**

```python
CAM_W         = 320             # 摄像头输出宽度
CAM_H         = 192             # 摄像头输出高度
PIX_FORMAT    = Sensor.RGB565   # 彩色原图
SAVE_DIR      = "/data/screen_capture"  # 保存到 SD 卡
KEY_GPIO      = 21              # 按键 GPIO
```

**操作流程：**

1. 用 CanMV IDE 打开并运行 `tools/get_data.py`
2. 在 CanMV IDE 工具 -> 保存当前打开的脚本到 CanMV 设备
3. 在小车上拍摄数据集

> **建议：** 拍摄时注意每类数字（1~8）的样本数量尽量均衡，避免某些数字样本过少影响模型泛化能力。

---

## 步骤二：X-AnyLabeling 标注

1. 在 `raw_data/` 下创建 `labels.txt`，写入 1~8 的类别名（每行一个）：
   ```
   1
   2
   3
   4
   5
   6
   7
   8
   ```
2. 下载 [X-AnyLabeling](https://github.com/CVHub520/X-AnyLabeling)，启动后选择 **YOLO 格式**，选择 Upload -> Label Classes 加载 `raw_data/labels.txt` 作为预定义类别
3. 打开 `./raw_data` 目录
4. 框选每个数字，标注为对应类别 1~8
5. 保存后，每张图生成同名 `.json`（标注元数据）和 `.txt`（YOLO 标签）文件，**直接保存到 `./raw_data`**

**标注完成后目录（示例：132 张图）：**

```
raw_data/
  labels.txt              ← 类别名称列表
  frame_000000.jpg        ← 原始图像
  frame_000000.json       ← X-AnyLabeling 元数据
  frame_000000.txt        ← YOLO 标签：class cx cy w h（归一化）
  frame_000001.jpg
  frame_000001.json
  frame_000001.txt
  ...
```

> YOLO 标签格式：每行 `<class> <x_center> <y_center> <width> <height>`，坐标均为归一化(0~1)。

---

## 步骤三：数据增强与数据集整理

`augment_data.py` 从 `raw_data/` 读取已标注的原图，随机增强后按比例划分为训练集和验证集，**直接输出 YOLOv5 格式的 `dataset/` 目录**。

```bash
python tools/augment_data.py --total 2000 --ratio 0.8
```

**参数说明：**

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--total` | 2000 | 增强后的目标总图片数 |
| `--ratio` | 0.8 | 训练集/验证集分割比例 |
| `--channels` | 3 | 图像通道数 (1=灰度, 3=彩色) |
| `--raw_dir` | `./raw_data` | 原图目录（含标注文件） |
| `--output_dir` | `./dataset` | 数据集输出目录 |

**增强策略（随机组合）：** 每张图依次经过几何变换（旋转-5°~5° 80%+缩放±10% 50%）→ 亮度对比度调整 50% → 高斯噪声 30%，各项有独立概率，几何变换的标签坐标同步修正。

**输出目录：**

```
dataset/
  dataset.yaml
  train/
    images/
      train_0000.jpg
      ...
    labels/
      train_0000.txt
      ...
  val/
    images/
      val_0000.jpg
      ...
    labels/
      val_0000.txt
      ...
```

> 增强图片时对应的 `.txt` 标注文件同步复制/生成。`dataset.yaml` 由脚本自动生成。

---

## 步骤四：微调 YOLOv5 Nano

```bash
# 安装依赖
pip install -r yolov5-master/requirements.txt

# 开始训练
python tools/finetune_yolov5n.py --imgsz-w 320 --imgsz-h 192 --channels 3
```

**参数说明：**

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--imgsz-w` | 320 | 模型输入宽度 (模型实际输入 N×3×H×W) |
| `--imgsz-h` | 192 | 模型输入高度 (模型实际输入 N×3×H×W) |
| `--channels` | 3 | 图像源通道数 (1=灰度, 3=RGB; 送入模型均为 3 通道) |
| `--epochs` | 60 | 训练轮数 |
| `--batch` | 16 | 批次大小 |
| `--weights` | `yolov5-master/yolov5n.pt` | 预训练权重 |

微调使用 `--rect` 矩形训练，**模型直接在 320×192 分辨率上微调，无 letterbox 填充**。
训练使用自定义超参数文件 `hyp.car_detection.yaml`，针对小目标数字检测优化。

**输出：** `output/last.pt`、`output/results.png`、`output/finetune_cfg.txt`（含 `imgsz_w`、`imgsz_h`、`channels`）

---

## 步骤五：导出 ONNX

```bash
python tools/export_onnx.py
```

自动读取 `output/finetune_cfg.txt` 中的参数（含通道数），将 `last.pt` 导出为 ONNX (opset 12)。

**输出：** `output/model.onnx`

---

## 步骤六：编译 K230 kmodel

```bash
# 安装 nncase 编译工具（需指定 2.9.0 版本，K230 支持）
pip install nncase==2.9.0 nncase-k230==2.9.0

# 编译
python tools/export_kmodel.py
```

**编译关键配置：**

- 目标平台：`k230`
- 量化方式：uint8 PTQ，NoClip 校准
- 校准数据：最多 500 张训练图片（自动适配灰度/彩色），数据不够则用全部
- 模型预处理内嵌：`mean=[0,0,0]`, `std=[255,255,255]`（等价于除以255）
- 通道数自动从 `finetune_cfg.txt` 读取

**输出：** `output/model.kmodel`（约 2MB）

---

## 步骤七：K230 端侧推理

1. 将 `output/model.kmodel` 部署到 K230：`/data/model/model.kmodel`
2. 在 CanMV IDE 中打开 `tools/inference_k230.py` 并运行

### 功能概述

推理脚本支持 **UART2 串口通信** 和 **物理按键触发** 两种方式获取识别结果，并采用 **投票机制** 提升稳定性。

### LCD 显示效果

- **左侧**：摄像头实时画面，检测到的数字用彩色框标记
  - 第 1 个数字（最左）— **红色**框
  - 第 2 个数字 — **绿色**框
  - 第 3 个数字 — **橙色**框
  - 第 4 个数字（最右）— **黄色**框
  - 每个框上方显示数字类别和置信度
- **摄像头画面下方**：识别结果字符串、实时 FPS、投票模式提示
- **右侧**：滚动日志面板

### UART2 串口通信

| 项目 | 说明 |
|------|------|
| 接口 | UART2 (TXD=GPIO11, RXD=GPIO12) |
| 波特率 | 115200 |
| 触发命令 | `get_number <秒数>` — 启动投票，持续指定秒数 |
| 返回结果 | 投票结束后返回最高频结果，如 `1 3 7\n`；无结果返回 `none\n` |

**示例交互（上位机发送）：**

```
> get_number 1
< vote_start 1
< 1 3 7         ← 1 秒后返回投票结果
```

### KEY 按键触发投票

按下 GPIO21 按键触发 **1 秒** 投票采集，结果通过 UART 输出。

### 投票机制

单帧检测可能因运动模糊、光照变化等出现不稳定结果。投票机制解决此问题：

1. 通过 UART 命令 `get_number <秒数>` 或按下 **KEY** 按键触发投票
2. 系统在指定时间内逐帧检测并收集所有结果
3. 投票结束后，统计出现频率最高的结果作为最终输出
4. LCD 显示 "VOTING" 倒计时提示

**控制台输出格式：**

```
1 3 7           ← 识别到 3 个数字（按画面从左到右排列）
                  ← 未识别到数字（空行）
```

### 可调参数（脚本顶部）

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `KMODEL_PATH` | `/data/model/model.kmodel` | 模型路径 |
| `PIX_FORMAT` | `Sensor.RGB565` | 摄像头像素格式 |
| `CONF_THRESH` | 0.75 | 检测置信度阈值 |
| `NMS_IOU_THRESH` | 0.45 | NMS 去重阈值 |
| `MAX_DIGITS` | 4 | 单帧最多识别数字个数 |

---

## 项目结构

```
CV for DC Motor Car/
├── tools/
│   ├── get_data.py           # K230 图像采集（320×192 RGB565）
│   ├── augment_data.py       # 数据增强（旋转+缩放+亮度对比度+噪声，支持灰度/彩色）
│   ├── finetune_yolov5n.py   # YOLOv5 Nano 微调训练
│   ├── export_onnx.py        # PyTorch → ONNX 导出
│   ├── export_kmodel.py      # ONNX → K230 kmodel 编译
│   └── inference_k230.py     # K230 端侧推理 (LCD 显示 + UART 串口 + 投票机制)
├── dataset/
│   ├── dataset.yaml          # 训练数据集配置（8类）
│   ├── train/images/         # 训练图像
│   ├── train/labels/         # 训练标签
│   ├── val/images/           # 验证图像
│   └── val/labels/           # 验证标签
├── raw_data/                  # K230 拍摄原图 + 标注文件
├── output/                   # 模型产出物
│   ├── last.pt               # PyTorch 权重
│   ├── model.onnx            # ONNX 模型
│   ├── model.kmodel          # K230 推理模型
│   ├── results.png           # 训练曲线
│   └── finetune_cfg.txt       # 微调配置（含 channels）
└── yolov5-master/            # YOLOv5 v7.0 源码
```
