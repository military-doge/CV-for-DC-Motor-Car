# YOLOv5n 逐帧推理 → LCD 显示（带日志面板）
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
LCD_W = 320
LCD_H = 192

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
sensor.set_framesize(width=LCD_W, height=LCD_H)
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
CH_SIZE = LCD_W * LCD_H
INPUT_BUF = bytearray(LCD_W * LCD_H * 3)

# 干跑（warm-up）
dummy_np = np.zeros((1, 3, LCD_H, LCD_W), dtype=np.uint8)
t = nn.from_numpy(dummy_np)
kpu.set_input_tensor(0, t)
kpu.run()
kpu.get_output_tensor(0)
log("[AI] model ready")

# ========== 6. NMS 后处理函数 ==========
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


def _nms(dets, iou_th):
    if not dets:
        return []
    dets = sorted(dets, key=lambda d: d[0], reverse=True)
    keep = []
    while dets:
        best = dets.pop(0)
        keep.append(best)
        remaining = []
        _, ax, ay, aw, ah = best
        for d in dets:
            _, bx, by, bw, bh = d
            if _iou(ax, ay, aw, ah, bx, by, bw, bh) < iou_th:
                remaining.append(d)
        dets = remaining
    return keep


def parse(out_np, th, nms_th):
    data = out_np
    while len(data.shape) > 2:
        data = data[0]
    ncols = data.shape[1]
    dets = []
    for i in range(data.shape[0]):
        if ncols >= 6:
            obj = float(data[i, 4])
            if obj < 0.2:
                continue
            c = obj * float(data[i, 5])
        else:
            c = float(data[i, 4])
        if c > th:
            dets.append((c, float(data[i, 0]), float(data[i, 1]),
                            float(data[i, 2]), float(data[i, 3])))
    dets = _nms(dets, nms_th)
    dets.sort(key=lambda d: d[1])
    return dets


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

        # --- 灰度图直接复制到 3 通道送入模型（分辨率统一，无需裁剪） ---
        gray = img.to_grayscale()
        gray_np = gray.to_numpy_ref()
        gray_data = gray_np.tobytes()
        INPUT_BUF[:CH_SIZE] = gray_data
        INPUT_BUF[CH_SIZE:CH_SIZE*2] = gray_data
        INPUT_BUF[CH_SIZE*2:CH_SIZE*3] = gray_data
        arr = np.frombuffer(INPUT_BUF, dtype=np.uint8).reshape((1, 3, LCD_H, LCD_W))

        # --- KPU 推理 ---
        kpu.set_input_tensor(0, nn.from_numpy(arr))
        kpu.run()
        out_all = kpu.get_output_tensor(0).to_numpy()

        # --- NMS 后处理 ---
        dets = parse(out_all, CONF_THRESH, NMS_IOU_THRESH)
        count = len(dets)

        # 画检测框（模型坐标 = LCD 坐标，分辨率统一）
        for d in dets:
            c, cx, cy, w, h = d
            x1 = int(cx - w / 2)
            y1 = int(cy - h / 2)
            bw = int(w)
            bh = int(h)
            img.draw_rectangle(x1, y1, bw, bh, color=(0, 255, 0), thickness=2)
            img.draw_string_advanced(x1, y1, 20, "%.2f" % c, color=(0, 255, 0))

        # ========== 合成 LCD 显示画面 ==========
        # 清空显示缓冲区
        display_buf.draw_rectangle(0, 0, DISP_W, DISP_H, color=(0, 0, 0), fill=True)

        # 粘贴摄像头画面到左上角
        display_buf.draw_image(img, CAM_X, CAM_Y)

        # --- 摄像头下方：状态信息 ---
        info_y = CAM_Y + LCD_H + 10
        display_buf.draw_string_advanced(10, info_y, 28,
            "iron-ball:" + str(count), color=(255, 255, 0))
        if fps_frame_cnt % 30 == 0:
            last_fps = int(clock.fps())
        display_buf.draw_string_advanced(10, info_y + 32, 28,
            str(last_fps) + "fps", color=(255, 255, 0))

        # --- 右侧日志面板 ---
        tx = LCD_W + 15
        ty = 10
        for line in _LOG:
            display_buf.draw_string_advanced(tx, ty, 18,
                line, color=(100, 255, 100))
            ty += 18
            if ty > DISP_H - 10:
                break

        Display.show_image(display_buf)

        gc.collect()

except KeyboardInterrupt:
    log("[INFO] user interrupted")
finally:
    sensor.stop()
    Display.deinit()
    MediaManager.deinit()
    log("[INFO] resources released")
