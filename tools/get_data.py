"""
K230 摄像头采集脚本 (LCD + IDE 双输出)
===========================================
LCD 实时预览, IDE 显示 LCD 合成画面, 按 KEY 按键保存当前帧到 SD 卡
"""

import time, os, sys

from machine import Pin
from machine import FPIOA

from media.sensor import *
from media.display import *
from media.media import *

import image
import gc

# ===================== 可配置参数 =====================
CAM_W         = 320     # 摄像头输出宽度 (模型输入 N×3×192×320)
CAM_H         = 192     # 摄像头输出高度
PIX_FORMAT    = Sensor.RGB565    # 像素格式 (RGB565 / GRAYSCALE)

# LCD 物理分辨率（ST7701 原生 800×480）
DISP_W        = 800
DISP_H        = 480

# 摄像头画面在 LCD 上的位置（左上角）
CAM_X         = 0
CAM_Y         = 0

SAVE_DIR      = "/data/screen_capture"             # 保存目录, 如 "/sdcard/frames/"; None 则不保存
KEY_GPIO      = 21               # 按键 GPIO 号
# =====================================================

# 1. 配置按键 GPIO
fpioa = FPIOA()
fpioa.set_function(21, FPIOA.GPIO21)
KEY = Pin(21, Pin.IN, Pin.PULL_UP)

# 2. 初始化摄像头传感器
sensor = Sensor()
sensor.reset()
sensor.set_framesize(width=CAM_W, height=CAM_H)
sensor.set_pixformat(PIX_FORMAT)

# 3. 初始化 LCD 显示屏（同时输出到 IDE）
Display.init(Display.ST7701, to_ide=True)

# 4. 创建 LCD 合成缓冲区（800×480）
display_buf = image.Image(DISP_W, DISP_H, image.RGB565)

# 5. 初始化媒体资源管理器
MediaManager.init()

# 6. 启动传感器
sensor.run()

clock = time.clock()
last_fps = 0
fps_frame_cnt = 0
frame_count = 0
save_count = 0
save_log = []       # 最近保存记录，显示在右侧面板
MAX_SAVE_LOG = 15

if SAVE_DIR:
    try:
        os.mkdir(SAVE_DIR)
    except OSError:
        pass  # 目录已存在
    # 扫描已有文件，断点续拍
    try:
        existing = [f for f in os.listdir(SAVE_DIR) if f.startswith("frame_") and f.endswith(".jpg")]
        if existing:
            nums = []
            for f in existing:
                try:
                    nums.append(int(f[6:12]))
                except:
                    pass
            if nums:
                save_count = max(nums) + 1
                print(f"[INFO] 检测到已有 {len(existing)} 张图片，从 frame_{save_count:06d} 继续")
    except:
        pass
    print(f"[INFO] 帧将保存到: {SAVE_DIR}")

print(f"[INFO] 摄像头 {CAM_W}×{CAM_H} 已启动")
print(f"[INFO] 按 KEY 键保存当前帧, Ctrl+C 停止")

try:
    while True:
        clock.tick()
        fps_frame_cnt += 1

        # 拍摄一帧
        img = sensor.snapshot()

        # ========== 合成 LCD/IDE 显示画面 ==========
        # 清空显示缓冲区
        display_buf.draw_rectangle(0, 0, DISP_W, DISP_H, color=(0, 0, 0), fill=True)

        # 粘贴摄像头画面到左上角
        display_buf.draw_image(img, CAM_X, CAM_Y)

        # 摄像头下方：FPS 和总保存数
        info_y = CAM_Y + CAM_H + 10
        if fps_frame_cnt % 30 == 0:
            last_fps = int(clock.fps())
        display_buf.draw_string_advanced(10, info_y, 28,
            str(last_fps) + " fps", color=(255, 255, 0))
        display_buf.draw_string_advanced(10, info_y + 32, 28,
            "saved: " + str(save_count), color=(255, 255, 0))

        # 右侧面板：最近保存记录
        px = CAM_W + 15
        py = 10
        display_buf.draw_string_advanced(px, py, 24,
            "[ saved files ]", color=(0, 200, 255))
        py += 30
        for line in save_log:
            display_buf.draw_string_advanced(px, py, 18,
                line, color=(100, 255, 100))
            py += 20
            if py > DISP_H - 10:
                break

        # 显示合成画面到 LCD + IDE
        Display.show_image(display_buf)

        # 按键检测 —— 按下保存当前帧
        if KEY.value() == 0:              # 按键被按下
            time.sleep_ms(10)             # 消抖
            if KEY.value() == 0:          # 确认按下
                if SAVE_DIR:
                    path = f"{SAVE_DIR}/frame_{save_count:06d}.jpg"
                    img.save(path, quality=95)
                    msg = path
                    print(f"[KEY] {path}")
                else:
                    msg = "#" + str(save_count) + " (no dir)"
                    print(f"[KEY] 按键触发 (SAVE_DIR 未配置, 未保存)")
                save_count += 1
                save_log.append(msg)
                if len(save_log) > MAX_SAVE_LOG:
                    save_log.pop(0)

                while not KEY.value():    # 等待按键松开
                    pass

        frame_count += 1
        gc.collect()

except KeyboardInterrupt:
    print("\n[INFO] 用户中断")
finally:
    # 清理资源
    sensor.stop()
    Display.deinit()
    MediaManager.deinit()
    print(f"[INFO] 共处理 {frame_count} 帧, 按键保存 {save_count} 帧, 资源已释放")
