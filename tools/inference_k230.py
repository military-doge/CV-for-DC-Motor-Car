# YOLOv5n 逐帧推理 → LCD 显示，最多识别 4 个数字（不同颜色框）
# 适用于 CanMV K230 + 3.5寸 MIPI LCD (ST7701)

import time

from media.sensor import *
from media.display import *
from media.media import *

import nncase_runtime as nn
import ulab.numpy as np
import image
import gc

# ===================== 可配置参数 =====================

# Sensor 输出 / 模型输入分辨率
CAM_W = 320
CAM_H = 192

# LCD 物理分辨率（ST7701 原生 800×480，剩余区域显示日志）
DISP_W = 800
DISP_H = 480

# 摄像头画面在 LCD 上的位置（左上角）
CAM_X = 0
CAM_Y = 0

# 模型权重路径
KMODEL_PATH = "/data/model/model.kmodel"

# 后处理参数
CONF_THRESH = 0.80
NMS_IOU_THRESH = 0.45

# 最多识别数字个数
MAX_DIGITS = 4

# 每个数字的框颜色 (按从左到右顺序)
DET_COLORS = [
    (255, 0, 0),     # 第1个（最左）— 红
    (0, 255, 0),     # 第2个 — 绿
    (0, 128, 255),   # 第3个 — 橙
    (255, 255, 0),   # 第4个（最右）— 黄
]

# =====================================================

# 日志缓冲区
_LOG = []
_MAX_LOG = 40


def log(msg):
    """同时输出到串口和 LCD 日志面板"""
    _LOG.append(str(msg))
    if len(_LOG) > _MAX_LOG:
        _LOG.pop(0)
    print(msg)


# ========== 1. 初始化摄像头 ==========
sensor = Sensor()
sensor.reset()
sensor.set_framesize(width=CAM_W, height=CAM_H)
sensor.set_pixformat(Sensor.RGB565)

# ========== 2. 初始化 LCD 显示屏 ==========
Display.init(Display.ST7701, to_ide=True)

# ========== 3. 创建显示缓冲区（800×480） ==========
display_buf = image.Image(DISP_W, DISP_H, image.RGB565)

# ========== 4. 启动媒体引擎和摄像头 ==========
MediaManager.init()
sensor.run()

# ========== 5. 加载 AI 模型 ==========
log("[AI] loading model...")
kpu = nn.kpu()
kpu.load_kmodel(KMODEL_PATH)
CH_SIZE = CAM_W * CAM_H
INPUT_BUF = bytearray(CAM_W * CAM_H * 3)

# 干跑（warm-up）
dummy_np = np.zeros((1, 3, CAM_H, CAM_W), dtype=np.uint8)
t = nn.from_numpy(dummy_np)
kpu.set_input_tensor(0, t)
kpu.run()
kpu.get_output_tensor(0)
log("[AI] model ready")

# ========== 6. 后处理函数 ==========
CLASS_NAMES = ["1", "2", "3", "4", "5", "6", "7", "8"]


def _iou(ax, ay, aw, ah, bx, by, bw, bh):
    a_x1 = ax - aw / 2
    a_y1 = ay - ah / 2
    a_x2 = ax + aw / 2
    a_y2 = ay + ah / 2
    b_x1 = bx - bw / 2
    b_y1 = by - bh / 2
    b_x2 = bx + bw / 2
    b_y2 = by + bh / 2
    x1 = max(a_x1, b_x1)
    y1 = max(a_y1, b_y1)
    x2 = min(a_x2, b_x2)
    y2 = min(a_y2, b_y2)
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = aw * ah
    area_b = bw * bh
    return inter / (area_a + area_b - inter + 1e-6)


def parse_digits(out_np, conf_th, nms_th):
    """
    YOLOv5 输出 → NMS → 按 x 排序 → 取最多 MAX_DIGITS 个
    返回 [(cls_id, conf, cx, cy, w, h), ...]
    """
    data = out_np
    while len(data.shape) > 2:
        data = data[0]
    ncols = data.shape[1]
    n_cls = ncols - 5  # 类别数

    raw = []
    for i in range(data.shape[0]):
        obj = float(data[i, 4])
        if obj < 0.2:
            continue
        for j in range(n_cls):
            c = obj * float(data[i, 5 + j])
            if c > conf_th:
                raw.append((c, float(data[i, 0]), float(data[i, 1]),
                            float(data[i, 2]), float(data[i, 3]), j))

    if not raw:
        return []

    # NMS
    raw = sorted(raw, key=lambda d: d[0], reverse=True)
    keep = []
    while raw:
        best = raw.pop(0)
        keep.append(best)
        remaining = []
        _, cx, cy, w, h = best[:5]
        for d in raw:
            _, bx, by, bw, bh = d[1:6]
            if _iou(cx, cy, w, h, bx, by, bw, bh) < nms_th:
                remaining.append(d)
        raw = remaining

    # 同数字去重: 每个类别只保留置信度最高的一个
    best_per_class = {}
    for d in keep:
        cls_id = d[5]
        if cls_id not in best_per_class or d[0] > best_per_class[cls_id][0]:
            best_per_class[cls_id] = d
    keep = list(best_per_class.values())

    # 按 x 坐标从左到右排序，取最多 MAX_DIGITS 个
    keep.sort(key=lambda d: d[1])
    return [(d[5], d[0], d[1], d[2], d[3], d[4]) for d in keep[:MAX_DIGITS]]


# ========== 7. 主循环 ==========
clock = time.clock()
last_fps = 0
fps_frame_cnt = 0
frame_count = 0

try:
    while True:
        clock.tick()
        fps_frame_cnt += 1
        frame_count += 1

        img = sensor.snapshot()

        # --- 灰度图直接复制到 3 通道送入模型 ---
        gray = img.to_grayscale()
        gray_np = gray.to_numpy_ref()
        gray_data = gray_np.tobytes()
        INPUT_BUF[:CH_SIZE] = gray_data
        INPUT_BUF[CH_SIZE:CH_SIZE * 2] = gray_data
        INPUT_BUF[CH_SIZE * 2:CH_SIZE * 3] = gray_data
        arr = np.frombuffer(INPUT_BUF, dtype=np.uint8).reshape((1, 3, CAM_H, CAM_W))

        # --- KPU 推理 ---
        kpu.set_input_tensor(0, nn.from_numpy(arr))
        kpu.run()
        out_all = kpu.get_output_tensor(0).to_numpy()

        # --- 后处理 ---
        dets = parse_digits(out_all, CONF_THRESH, NMS_IOU_THRESH)
        count = len(dets)

        # 画检测框（每个数字不同颜色）
        for idx, d in enumerate(dets):
            cls_id, c, cx, cy, w, h = d
            x1 = int(cx - w / 2)
            y1 = int(cy - h / 2)
            bw = int(w)
            bh = int(h)
            color = DET_COLORS[idx] if idx < MAX_DIGITS else (255, 255, 255)
            label = "%s %.2f" % (CLASS_NAMES[cls_id], c)
            img.draw_rectangle(x1, y1, bw, bh, color=color, thickness=2)
            img.draw_string_advanced(x1, y1 - 18, 18, label, color=color)

        # ========== 合成 LCD 显示画面 ==========
        display_buf.draw_rectangle(0, 0, DISP_W, DISP_H, color=(0, 0, 0), fill=True)

        # 粘贴摄像头画面到左上角
        display_buf.draw_image(img, CAM_X, CAM_Y)

        # --- 摄像头下方：状态信息 ---
        info_y = CAM_Y + CAM_H + 10
        digit_str = " ".join(CLASS_NAMES[d[0]] for d in dets) if dets else "none"
        display_buf.draw_string_advanced(10, info_y, 28,
            "digits: " + digit_str, color=(255, 255, 0))
        if fps_frame_cnt % 30 == 0:
            last_fps = int(clock.fps())
        display_buf.draw_string_advanced(10, info_y + 32, 28,
            str(last_fps) + " fps", color=(255, 255, 0))

        # --- 右侧日志面板 ---
        tx = CAM_W + 15
        ty = 10
        for line in _LOG:
            display_buf.draw_string_advanced(tx, ty, 18,
                line, color=(100, 255, 100))
            ty += 18
            if ty > DISP_H - 10:
                break

        Display.show_image(display_buf)

        # 控制台输出识别结果
        if dets:
            print(" ".join(CLASS_NAMES[d[0]] for d in dets))
        else:
            print()

        gc.collect()

except KeyboardInterrupt:
    log("[INFO] user interrupted")
finally:
    sensor.stop()
    Display.deinit()
    MediaManager.deinit()
    log("[INFO] resources released")
