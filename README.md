# CV for DC Motor Car Multi Targe

基于 YOLOv5 Nano 的多目标检测项目，完整流程从 K230 采集图像、标注、增强、训练、导出，最终部署到 K230 端侧推理。

在本案例中：
- **检测目标**：数字 1~8（共 8 类）
- **输入分辨率**：320×192 灰度图
- **每帧输出**：0~4 个数字，按画面从左到右排序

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
| `--raw_dir` | `./raw_data` | 原图目录（含标注文件） |
| `--output_dir` | `./dataset` | 数据集输出目录 |

**增强策略（随机组合）：** 每张图依次经过几何变换（旋转80%+缩放50%+剪切30%）→ 亮度对比度调整50% → 高斯噪声30%，各项有独立概率，几何变换的标签坐标同步修正。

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
python tools/finetune_yolov5n.py --imgsz-w 320 --imgsz-h 192 --channels 1
```

**参数说明：**

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--imgsz-w` | 320 | 模型输入宽度 (模型实际输入 N×3×H×W) |
| `--imgsz-h` | 192 | 模型输入高度 (模型实际输入 N×3×H×W) |
| `--channels` | 1 | 图像源通道数 (1=灰度, 送入模型时复制为 3 通道) |
| `--epochs` | 100 | 训练轮数 |
| `--batch` | 16 | 批次大小 |
| `--weights` | `yolov5-master/yolov5n.pt` | 预训练权重 |

微调使用 `--rect` 矩形训练，**模型直接在 320×192 分辨率上微调，无 letterbox 填充**。

**输出：** `output/last.pt`、`output/results.png`、`output/finetune_cfg.txt`

---

## 步骤五：导出 ONNX

```bash
python tools/export_onnx.py
```

自动读取 `output/finetune_cfg.txt` 中的参数，将 `last.pt` 导出为 ONNX (opset 12)。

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
- 校准数据：最多 500 张训练图片，数据不够则用全部
- 模型预处理内嵌：`mean=[0,0,0]`, `std=[255,255,255]`（等价于除以255）

**输出：** `output/model.kmodel`（约 2MB）

---

## 步骤七：K230 端侧推理

1. 将 `output/model.kmodel` 部署到 K230：`/data/model/model.kmodel`
2. 在 CanMV IDE 中打开 `tools/inference_k230.py` 并运行

**LCD 显示效果：**

- 左侧：摄像头实时画面，检测到的数字用彩色框标记
  - 第 1 个数字（最左）— **红色**框
  - 第 2 个数字 — **绿色**框
  - 第 3 个数字 — **橙色**框
  - 第 4 个数字（最右）— **黄色**框
  - 每个框上方显示数字类别和置信度
- 摄像头画面下方：识别结果字符串和实时 FPS
- 右侧：滚动日志面板

**控制台输出格式：**

```
1 3 7           ← 识别到 3 个数字（按画面从左到右排列）
                  ← 未识别到数字（空行）
```

**可调参数（脚本顶部）：**

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `KMODEL_PATH` | `/data/model/model.kmodel` | 模型路径 |
| `CONF_THRESH` | 0.80 | 检测置信度阈值 |
| `NMS_IOU_THRESH` | 0.45 | NMS 去重阈值 |
| `MAX_DIGITS` | 4 | 单帧最多识别数字个数 |

---

## 项目结构

```
CV for DC Motor Car/
├── tools/
│   ├── get_data.py           # K230 图像采集（320×192 灰度）
│   ├── augment_data.py       # 数据增强（旋转+缩放+剪切+亮度对比度+噪声）
│   ├── finetune_yolov5n.py   # YOLOv5 Nano 微调训练
│   ├── export_onnx.py        # PyTorch → ONNX 导出
│   ├── export_kmodel.py      # ONNX → K230 kmodel 编译
│   └── inference_k230.py     # K230 端侧推理 (LCD 显示 + 彩色数字框)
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
│   └── finetune_cfg.txt       # 微调配置
└── yolov5-master/            # YOLOv5 v7.0 源码
```

---
