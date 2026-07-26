"""
YOLOv5 Nano 微调脚本

统一工作尺寸: 训练/导出/推理全用同一 W×H。
YOLOv5 的 --img 只接受单 int (正方形 letterbox), 但这不影响:
模型全卷积, 训练时 letterbox 保持内容宽高比无变形, 导出/推理时直接用 W×H。

用法:
  python tools/finetune_yolov5n.py --imgsz-w 320 --imgsz-h 192 --channels 1
"""

import os
import re
import sys
import argparse
import subprocess
import shutil
from tqdm import tqdm

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
YOLOV5_DIR = os.path.join(PROJECT_DIR, "yolov5-master")
DATASET_DIR = os.path.join(PROJECT_DIR, "dataset")
OUTPUT_DIR = os.path.join(PROJECT_DIR, "output")


def parse_args():
    parser = argparse.ArgumentParser(description="YOLOv5n 微调")
    parser.add_argument("--imgsz-w", type=int, default=320,
                        help="模型输入宽度 (整个管线统一)")
    parser.add_argument("--imgsz-h", type=int, default=192,
                        help="模型输入高度 (整个管线统一)")
    parser.add_argument("--channels", type=int, default=1, choices=[1, 3],
                        help="图像源通道数 (1=灰度, 3=RGB; 送入模型均为 3 通道)")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--weights", type=str,
                        default=os.path.join(YOLOV5_DIR, "yolov5n.pt"))
    return parser.parse_args()


def train(args, yaml_path):
    """运行训练"""
    device = ""
    try:
        import torch
        device = "0" if torch.cuda.is_available() else "cpu"
    except ImportError:
        device = "cpu"

    # YOLOv5 --img 传入 max 边长, 配合 --rect 做矩形训练,
    # 所有图统一 W×H, letterbox 不填充到正方形
    train_imgsz = max(args.imgsz_w, args.imgsz_h)

    train_script = os.path.join(YOLOV5_DIR, "train.py")
    cmd = [
        sys.executable, train_script,
        "--img", str(train_imgsz),
        "--batch", str(args.batch),
        "--epochs", str(args.epochs),
        "--data", yaml_path,
        "--weights", args.weights,
        "--workers", "2",
        "--project", os.path.join(YOLOV5_DIR, "runs", "train"),
        "--name", "exp_car",
        "--exist-ok",
        "--rect",  # 矩形训练: 所有图统一 320×192, 不做 letterbox 填充到正方形
        "--hyp", os.path.join(YOLOV5_DIR, "data", "hyps", "hyp.no-augmentation.yaml"),
    ]
    if device:
        cmd += ["--device", device]

    print(f"\n开始训练:")
    print(f"  训练尺寸: {args.imgsz_w}×{args.imgsz_h} (W×H, 矩形训练 --rect)")
    print(f"  无 letterbox 填充, 模型输入为 N×3×{args.imgsz_h}×{args.imgsz_w}")
    print(f"  channels={args.channels} (源 {'灰度' if args.channels == 1 else 'RGB'}, 复制到 3 通道送模型)")
    print(f"  epochs={args.epochs}, batch={args.batch}, device={device}\n")

    pbar = tqdm(total=args.epochs, desc="Training", unit="epoch",
                bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} epochs [{elapsed}<{remaining}]")

    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, bufsize=1, env=env, encoding="utf-8", errors="replace")

    epoch_pattern = re.compile(r"Epoch\s+(\d+)/")

    for line in process.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        match = epoch_pattern.search(line)
        if match:
            pbar.n = int(match.group(1))
            pbar.refresh()

    process.wait()
    pbar.close()
    if process.returncode != 0:
        raise RuntimeError(f"训练失败, return code {process.returncode}")


def collect_output(args):
    """提取需要的文件到 output/"""
    exp_dir = os.path.join(YOLOV5_DIR, "runs", "train", "exp_car")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    last_pt = os.path.join(exp_dir, "weights", "last.pt")
    if os.path.exists(last_pt):
        dst = os.path.join(OUTPUT_DIR, "last.pt")
        shutil.copy2(last_pt, dst)
        print(f"  last.pt -> {OUTPUT_DIR}")

    results = os.path.join(exp_dir, "results.png")
    if os.path.exists(results):
        shutil.copy2(results, os.path.join(OUTPUT_DIR, "results.png"))
        print(f"  results.png -> {OUTPUT_DIR}")

    # 保存训练配置供导出脚本读取
    cfg_path = os.path.join(OUTPUT_DIR, "finetune_cfg.txt")
    with open(cfg_path, "w") as f:
        f.write(f"imgsz_w={args.imgsz_w}\n")
        f.write(f"imgsz_h={args.imgsz_h}\n")
        f.write(f"channels={args.channels}\n")
    print(f"  训练配置 -> {cfg_path}")

    shutil.rmtree(exp_dir, ignore_errors=True)


def main():
    args = parse_args()

    print("=== YOLOv5 Nano 微调 ===")

    print("[1/2] 检查数据集...")
    yaml_path = os.path.join(DATASET_DIR, "dataset.yaml")
    if not os.path.exists(yaml_path):
        print(f"  错误: {yaml_path} 不存在, 请先运行 augment_data.py")
        sys.exit(1)
    print(f"  数据集: {yaml_path}")

    ultralytics_dir = os.path.join(os.environ.get("APPDATA", ""), "Ultralytics")
    if ultralytics_dir:
        os.makedirs(ultralytics_dir, exist_ok=True)
        dst = os.path.join(ultralytics_dir, "Arial.ttf")
        if not os.path.exists(dst):
            src = os.path.join(os.environ.get("WINDIR", "C:\\Windows"), "Fonts", "arial.ttf")
            if os.path.exists(src):
                shutil.copy2(src, dst)

    print("[2/2] 开始训练...")
    train(args, yaml_path)

    print("\n收集输出文件...")
    collect_output(args)

    print(f"\n完成! 输出目录: {OUTPUT_DIR}")
    print(f"  - last.pt       (微调权重, 3×{args.imgsz_h}×{args.imgsz_w})")
    print(f"  - results.png")
    print(f"  - finetune_cfg.txt (供导出脚本读取)")


if __name__ == "__main__":
    main()
