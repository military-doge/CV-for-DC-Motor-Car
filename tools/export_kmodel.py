"""
ONNX → K230 kmodel 脚本

用法: python tools/export_kmodel.py [--imgsz-w 320] [--imgsz-h 192]
       (如不传参, 自动从 output/finetune_cfg.txt 读取)
"""

import os
import sys
import math
import argparse
import numpy as np
import nncase

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(PROJECT_DIR, "output")

TARGET = "k230"


def parse_args():
    parser = argparse.ArgumentParser(description="ONNX → K230 kmodel")
    parser.add_argument("--imgsz-w", type=int, default=None,
                        help="模型输入宽度 (默认从 finetune_cfg.txt 读取)")
    parser.add_argument("--imgsz-h", type=int, default=None,
                        help="模型输入高度 (默认从 finetune_cfg.txt 读取)")
    return parser.parse_args()


def load_finetune_cfg():
    cfg = {"imgsz_w": 320, "imgsz_h": 192, "channels": 3}
    cfg_path = os.path.join(OUTPUT_DIR, "finetune_cfg.txt")
    if os.path.exists(cfg_path):
        with open(cfg_path) as f:
            for line in f:
                line = line.strip()
                if "=" in line:
                    k, v = line.split("=", 1)
                    cfg[k.strip()] = int(v.strip())
    return cfg


def find_onnx():
    onnx_path = os.path.join(OUTPUT_DIR, "model.onnx")
    if not os.path.exists(onnx_path):
        print(f"错误: {onnx_path} 不存在，请先运行 export_onnx.py")
        sys.exit(1)
    return onnx_path


def read_model_file(model_file):
    with open(model_file, 'rb') as f:
        return f.read()


def generate_data(input_shape, batch, channels=3):
    """从训练集加载真实图片做 PTQ 校准"""
    import cv2

    h, w = input_shape[2], input_shape[3]  # H, W

    train_img_dir = os.path.join(PROJECT_DIR, "dataset", "train", "images")
    img_files = sorted([
        os.path.join(train_img_dir, f)
        for f in os.listdir(train_img_dir)
        if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))
    ])

    if not img_files:
        # fallback
        print("  警告: 无训练图片, 用随机噪声校准")
        data = []
        for i in range(batch):
            if channels == 1:
                img_data = np.random.randint(0, 256, (h, w), dtype=np.uint8)
                img_data = np.stack([img_data] * 3, axis=0)
            else:
                img_data = np.random.randint(0, 256, (3, h, w), dtype=np.uint8)
            data.append([img_data[np.newaxis, ...]])
        return np.array(data)

    batch = min(batch, len(img_files))
    data = []
    for i in range(batch):
        if channels == 1:
            img = cv2.imread(img_files[i], cv2.IMREAD_GRAYSCALE)
            img = cv2.resize(img, (w, h))
            img_data = np.stack([img] * 3, axis=0)  # (3, H, W), R=G=B=gray
        else:
            img = cv2.imread(img_files[i], cv2.IMREAD_COLOR)
            img = cv2.resize(img, (w, h))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # BGR→RGB
            img_data = np.transpose(img, (2, 0, 1))  # HWC→CHW, (3, H, W)
        data.append([img_data[np.newaxis, ...]])

    print(f"  校准图片: {batch} 张 ({'彩色' if channels == 3 else '灰度'})")
    return np.array(data)


def main():
    args = parse_args()
    cfg = load_finetune_cfg()
    w = args.imgsz_w or cfg["imgsz_w"]
    h = args.imgsz_h or cfg["imgsz_h"]

    onnx_path = find_onnx()
    print(f"ONNX: {onnx_path}")
    print(f"  编译尺寸: {w}×{h} (W×H)")

    # K230 要求输入尺寸是 32 的倍数, 自动对齐
    input_width = int(math.ceil(w / 32.0)) * 32
    input_height = int(math.ceil(h / 32.0)) * 32
    input_shape = [1, 3, input_height, input_width]

    if input_width != w or input_height != h:
        print(f"  注意: {w}×{h} 不是 32 的倍数, 对齐到 {input_width}×{input_height}")

    # K230 编译配置
    compile_options = nncase.CompileOptions()
    compile_options.target = TARGET
    compile_options.preprocess = True
    compile_options.swapRB = False
    compile_options.input_shape = input_shape
    compile_options.input_type = 'uint8'
    compile_options.input_range = [0, 255]
    compile_options.mean = [0, 0, 0]
    compile_options.std = [255, 255, 255]
    compile_options.input_layout = "NCHW"

    compiler = nncase.Compiler(compile_options)

    model_content = read_model_file(onnx_path)
    import_options = nncase.ImportOptions()
    compiler.import_onnx(model_content, import_options)

    ptq_options = nncase.PTQTensorOptions()
    ptq_options.samples_count = 500  # 最多 500 张，数据不够则用全部
    ptq_options.calibrate_method = 'NoClip'
    ptq_options.quant_type = 'uint8'
    ptq_options.w_quant_type = 'uint8'
    ptq_options.set_tensor_data(generate_data(input_shape, ptq_options.samples_count,
                                                    channels=cfg.get("channels", 1)))
    compiler.use_ptq(ptq_options)

    print("正在编译 K230 kmodel ...")
    compiler.compile()
    kmodel = compiler.gencode_tobytes()

    kmodel_path = os.path.join(OUTPUT_DIR, "model.kmodel")
    with open(kmodel_path, 'wb') as f:
        f.write(kmodel)

    print(f"\n完成!")
    print(f"K230 模型: {kmodel_path}")
    print(f"  输入: {input_shape} (uint8, NCHW)")
    print(f"  量化: uint8 PTQ (NoClip)")


if __name__ == '__main__':
    main()
