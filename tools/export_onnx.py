"""
PT → ONNX 脚本

用法: python tools/export_onnx.py [--imgsz-w 320] [--imgsz-h 192]
       (如不传参, 自动从 output/finetune_cfg.txt 读取)
"""

import os
import sys
import argparse

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
YOLOV5_DIR = os.path.join(PROJECT_DIR, "yolov5-master")
OUTPUT_DIR = os.path.join(PROJECT_DIR, "output")


def parse_args():
    parser = argparse.ArgumentParser(description="PT → ONNX")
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


def find_pt():
    pt_files = [f for f in os.listdir(OUTPUT_DIR) if f.endswith(".pt")]
    if not pt_files:
        print(f"错误: output/ 中未找到 .pt 文件")
        sys.exit(1)
    return os.path.join(OUTPUT_DIR, pt_files[0])


def main():
    args = parse_args()
    cfg = load_finetune_cfg()
    w = args.imgsz_w or cfg["imgsz_w"]
    h = args.imgsz_h or cfg["imgsz_h"]

    sys.path.insert(0, YOLOV5_DIR)

    pt_path = find_pt()
    print(f"PT: {pt_path}")
    print(f"  导出尺寸: {w}×{h} (W×H)")

    for f in list(os.listdir(OUTPUT_DIR)):
        if f.startswith("model.onnx"):
            os.remove(os.path.join(OUTPUT_DIR, f))

    import torch
    from models.experimental import attempt_load

    model = attempt_load(pt_path, device="cpu")
    model.eval()
    model.model[-1].export = True

    dummy = torch.zeros(1, 3, h, w)  # NCHW

    onnx_path = os.path.join(OUTPUT_DIR, "model.onnx")

    torch.onnx.export(
        model,
        dummy,
        onnx_path,
        opset_version=12,
        input_names=["images"],
        output_names=["output"],
    )

    # 修复 ONNX (删除 Reshape 节点的 allowzero 属性, nncase 不兼容)
    import onnx
    onnx_model = onnx.load(onnx_path)
    for node in onnx_model.graph.node:
        if node.op_type == "Reshape":
            attrs_to_remove = [a for a in node.attribute if a.name == "allowzero"]
            for attr in attrs_to_remove:
                node.attribute.remove(attr)

    onnx.save(onnx_model, onnx_path)

    print(f"ONNX 已保存: {onnx_path}")
    print(f"  输入形状: (1, 3, {h}, {w})")


if __name__ == "__main__":
    main()
