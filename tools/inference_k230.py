"""
K230 摄像头采集脚本
===========================================
IDE 虚拟显示预览, 按 KEY 按键保存当前帧到 SD 卡
"""

import time, os, sys

from machine import Pin
from machine import FPIOA

from media.sensor import *
from media.display import *
from media.media import *

# ===================== 可配置参数 =====================
OUT_WIDTH     = 320     # 输出宽度 (模型输入 N×3×192×320)
OUT_HEIGHT    = 192     # 输出高度
PIX_FORMAT    = Sensor.RGB565       # 像素格式 (RGB565 / GRAYSCALE)
DISPLAY_MODE  = Display.VIRT     # IDE 虚拟显示

SAVE_DIR      = "/data/screen_capture"             # 保存目录, 如 "/sdcard/frames/"; None 则不保存
KEY_GPIO      = 21               # 按键 GPIO 号
# =====================================================

# 1. 配置按键 GPIO
fpioa = FPIOA()
fpioa.set_function(21, FPIOA.GPIO21)
KEY = Pin(21, Pin.IN, Pin.PULL_UP)

# 2. 初始化摄像头传感器
sensor = Sensor(width=OUT_WIDTH, height=OUT_HEIGHT)
sensor.reset()
sensor.set_framesize(width=OUT_WIDTH, height=OUT_HEIGHT)
sensor.set_pixformat(PIX_FORMAT)

# 3. 初始化显示
Display.init(DISPLAY_MODE, width=OUT_WIDTH, height=OUT_HEIGHT, to_ide=True)

# 4. 初始化媒体资源管理器
MediaManager.init()

# 5. 启动传感器
sensor.run()

# ===== AI 模块 =====
import nncase_runtime as nn
import ulab.numpy as np
import image
import gc

KMODEL_PATH = "/data/model/model.kmodel"
kpu = nn.kpu()
kpu.load_kmodel(KMODEL_PATH)

MODEL_W, MODEL_H = 320, 192
INPUT_BUF = bytearray(MODEL_W * MODEL_H * 3)
CH_SIZE = MODEL_W * MODEL_H
CONF_THRESH = 0.5
CLASSES = ["0","1","2","3","4","5","6","7","8"]
# 干跑
dummy = bytearray(MODEL_W * MODEL_H * 3)
t = nn.from_numpy(np.frombuffer(dummy, dtype=np.uint8).reshape((1, 3, MODEL_H, MODEL_W)))
kpu.set_input_tensor(0, t)
kpu.run()
kpu.get_output_tensor(0)
print("[AI] model ready")

def parse(out_np, th):
    """取每类最高置信度，按 x 坐标从左到右排序，返回最多4个 [cls_id, ...]"""
    data = out_np[0]
    best = [0.0] * 9        # 每个类的最高置信度
    best_idx = [-1] * 9     # 对应检测的行索引
    for i in range(data.shape[0]):
        obj = float(data[i, 4])
        if obj < 0.2:
            continue
        for j in range(9):
            c = obj * float(data[i, 5+j])
            if c > best[j]:
                best[j] = c
                best_idx[j] = i
    # 收集超过阈值的检测
    dets = []
    for j in range(9):
        if best[j] > th:
            cx = float(data[best_idx[j], 0])   # x 坐标用于排序
            dets.append((cx, j))
    # 按 x 从左到右排序
    n = len(dets)
    for i in range(n):
        for k in range(i+1, n):
            if dets[k][0] < dets[i][0]:
                dets[i], dets[k] = dets[k], dets[i]
    # 返回最多4个类别ID
    return [d[1] for d in dets[:4]]

clock = time.clock()
frame_count = 0
save_count = 0

if SAVE_DIR:
    try:
        os.mkdir(SAVE_DIR)
    except OSError:
        pass  # 目录已存在
    print(f"[INFO] 帧将保存到: {SAVE_DIR}")

print(f"[INFO] 摄像头 {OUT_WIDTH}x{OUT_HEIGHT} 已启动")
print(f"[INFO] 按 KEY 键保存当前帧, Ctrl+C 停止")

try:
    while True:
        clock.tick()

        # 拍摄一帧 + 立即显示
        img = sensor.snapshot()
        Display.show_image(img)

        # AI 推理
        gray = img.to_grayscale()
        gray_data = gray.bytearray()
        INPUT_BUF[:CH_SIZE] = gray_data
        INPUT_BUF[CH_SIZE:CH_SIZE*2] = gray_data
        INPUT_BUF[CH_SIZE*2:CH_SIZE*3] = gray_data
        arr = np.frombuffer(INPUT_BUF, dtype=np.uint8).reshape((1, 3, MODEL_H, MODEL_W))
        kpu.set_input_tensor(0, nn.from_numpy(arr))
        kpu.run()
        out_np = kpu.get_output_tensor(0).to_numpy()
        ids = parse(out_np, CONF_THRESH)
        if ids:
            line = " ".join(str(CLASSES[i]) for i in ids)
            print(line)
        else:
            print()

        # 按键检测 —— 按下保存当前帧
        if KEY.value() == 0:              # 按键被按下
            time.sleep_ms(10)             # 消抖
            if KEY.value() == 0:          # 确认按下
                if SAVE_DIR:
                    path = f"{SAVE_DIR}/frame_{save_count:06d}.jpg"
                    img.save(path, quality=95)
                    print(f"[KEY] 已保存第 {save_count} 帧 → {path}")
                else:
                    print(f"[KEY] 按键触发 (SAVE_DIR 未配置, 未保存)")
                save_count += 1

                while not KEY.value():    # 等待按键松开
                    pass

        frame_count += 1

        # 每秒打印一次帧率
        if frame_count % 30 == 0:
            print(f"FPS: {clock.fps():.2f}")

        # 每帧 GC 防止堆碎片导致帧率下降
        gc.collect()

except KeyboardInterrupt:
    print("\n[INFO] 用户中断")
finally:
    # 6. 清理资源
    sensor.stop()
    Display.deinit()
    MediaManager.deinit()
    print(f"[INFO] 共处理 {frame_count} 帧, 按键保存 {save_count} 帧, 资源已释放")
