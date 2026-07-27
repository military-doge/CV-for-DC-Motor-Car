"""
数据增强与数据集整理脚本
用法: python augment_data.py --total 400 --ratio 0.8

从 raw_data/ 读取已标注的原图，随机组合多种增强:
  几何 (旋转80% + 缩放±20%50% + 剪切±5°30%) → 亮度对比度50% → 高斯噪声30%
按比例划分为训练集和验证集，直接输出 YOLOv5 格式的 dataset/ 目录。

几何变换使用统一仿射矩阵，标签坐标同步变换；像素级变换标签不变。
"""

import os
import math
import cv2
import numpy as np
import random
import argparse
import shutil
from glob import glob


def parse_args():
    parser = argparse.ArgumentParser(description="数据增强与数据集整理")
    parser.add_argument("--total", type=int, default=2000, help="增强后的目标总图片数")
    parser.add_argument("--ratio", type=float, default=0.8, help="训练集比例 (默认 0.8)")
    parser.add_argument("--channels", type=int, default=3, choices=[1, 3],
                        help="图像通道数 (1=灰度, 3=彩色)")
    parser.add_argument("--raw_dir", type=str, default=r"./raw_data")
    parser.add_argument("--output_dir", type=str, default=r"./dataset")
    return parser.parse_args()


def load_data(raw_dir, channels):
    """加载原始图片及其对应的 .txt 标注文件（跳过 .json）"""
    paths = []
    for ext in ["*.jpg", "*.JPG", "*.png", "*.PNG", "*.bmp", "*.BMP"]:
        paths.extend(glob(os.path.join(raw_dir, ext)))
    paths = sorted(set(paths))

    read_flag = cv2.IMREAD_GRAYSCALE if channels == 1 else cv2.IMREAD_COLOR
    data = []
    for p in paths:
        txt_path = os.path.splitext(p)[0] + ".txt"
        if os.path.exists(txt_path):
            img = cv2.imread(p, read_flag)
            if img is not None:
                with open(txt_path, "r") as f:
                    label = f.read()
                data.append((img, label))
    if not data:
        raise FileNotFoundError(f"未在 {raw_dir} 中找到可读图片及对应的 .txt 标注文件")
    return data


def apply_geometric(img, label):
    """
    组合几何变换: 旋转(80%) + 缩放±20%(50%) + 剪切±5°(30%)。
    每项独立概率，构建统一仿射矩阵一次变换，标签同步变换。
    """
    h, w = img.shape[:2]

    angle = random.uniform(-10, 10) if random.random() < 0.8 else 0.0
    scale = random.uniform(0.8, 1.2) if random.random() < 0.5 else 1.0
    shear = random.uniform(-5, 5) if random.random() < 0.3 else 0.0

    if angle == 0.0 and scale == 1.0 and shear == 0.0:
        return img, label

    # 构建组合 3x3 仿射矩阵: T_center @ RotScale @ Shear @ C_origin
    C = np.eye(3, dtype=np.float64)
    C[:2, 2] = -w / 2, -h / 2

    S_mat = np.eye(3, dtype=np.float64)
    sr = math.radians(shear)
    S_mat[0, 1] = math.tan(sr)
    S_mat[1, 0] = math.tan(sr)

    R = np.eye(3, dtype=np.float64)
    R[:2] = cv2.getRotationMatrix2D(center=(0, 0), angle=angle, scale=scale)

    T = np.eye(3, dtype=np.float64)
    T[:2, 2] = w / 2, h / 2

    M = T @ R @ S_mat @ C  # 3x3

    # 变换图像
    warped = cv2.warpAffine(img, M[:2], (w, h), borderMode=cv2.BORDER_CONSTANT)

    # 变换标签
    new_lines = []
    for line in label.strip().split("\n"):
        if not line.strip():
            continue
        parts = line.split()
        cls = parts[0]
        cx, cy, bw, bh = [float(x) for x in parts[1:5]]

        x1 = (cx - bw / 2) * w
        y1 = (cy - bh / 2) * h
        x2 = (cx + bw / 2) * w
        y2 = (cy + bh / 2) * h
        corners = np.array([[x1, y1, 1], [x2, y1, 1], [x2, y2, 1], [x1, y2, 1]])

        transformed = (M @ corners.T).T[:, :2]

        nx1, ny1 = transformed[:, 0].min(), transformed[:, 1].min()
        nx2, ny2 = transformed[:, 0].max(), transformed[:, 1].max()

        nx1 = np.clip(nx1, 0, w)
        ny1 = np.clip(ny1, 0, h)
        nx2 = np.clip(nx2, 0, w)
        ny2 = np.clip(ny2, 0, h)

        new_cx = ((nx1 + nx2) / 2) / w
        new_cy = ((ny1 + ny2) / 2) / h
        new_bw = (nx2 - nx1) / w
        new_bh = (ny2 - ny1) / h

        new_lines.append(f"{cls} {new_cx:.6f} {new_cy:.6f} {new_bw:.6f} {new_bh:.6f}")

    return warped, "\n".join(new_lines) + "\n"


def adjust_brightness_contrast(img):
    """
    亮度对比度调整 (像素级，标签不变)
    参考 YOLO augment_hsv 的 vgain=0.4 (乘性 [0.6, 1.4])，幅度适当收窄。
    """
    alpha = random.uniform(0.85, 1.15)   # 对比度 ±15% (YOLO 无对比度，保守设置)
    beta = random.randint(-25, 25)       # 亮度偏移，约等价 YOLO vgain 对中灰像素的效果
    return cv2.convertScaleAbs(img, alpha=alpha, beta=beta)


def add_gaussian_noise(img):
    """人眼刚刚有感知的高斯噪声 (sigma 1~3)"""
    sigma = random.uniform(1, 3)
    noise = np.random.randn(*img.shape) * sigma
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def generate_dataset_yaml(output_dir):
    """生成 dataset.yaml (相对路径, 从 YOLOv5 根目录寻址)"""
    yaml_path = os.path.join(output_dir, "dataset.yaml")
    # YOLOv5 从自身目录 yolov5-master/ 解析路径, 需加 ../ 回到项目根
    prefix = "../dataset"
    with open(yaml_path, "w") as f:
        f.write(f"train: {prefix}/train/images\n")
        f.write(f"val: {prefix}/val/images\n")
        f.write("nc: 8\n")
        f.write("names: ['1', '2', '3', '4', '5', '6', '7', '8']\n")
    print(f"  生成 {yaml_path}")


def save_split(images, labels, output_dir, split, prefix):
    """保存图片和标签到 YOLOv5 images/ + labels/ 子目录"""
    img_dir = os.path.join(output_dir, split, "images")
    lbl_dir = os.path.join(output_dir, split, "labels")
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(lbl_dir, exist_ok=True)
    for i, (img, label) in enumerate(zip(images, labels)):
        name = f"{prefix}_{i:04d}"
        cv2.imwrite(os.path.join(img_dir, f"{name}.jpg"), img)
        with open(os.path.join(lbl_dir, f"{name}.txt"), "w") as f:
            f.write(label)


def main():
    args = parse_args()
    random.seed(42)
    np.random.seed(42)

    # 1. 加载原始数据
    print(f"[1/4] 加载原始数据: {args.raw_dir}  ({'灰度' if args.channels == 1 else '彩色'})")
    raw_data = load_data(args.raw_dir, args.channels)
    n_raw = len(raw_data)
    print(f"  已标注图片: {n_raw} 张")

    originals_img = [d[0] for d in raw_data]
    originals_lbl = [d[1] for d in raw_data]

    # 2. 增强 (随机组合: 几何变换 → 亮度对比度 → 高斯噪声)
    need = args.total - n_raw
    augmented_img, augmented_lbl = [], []
    if need <= 0:
        print(f"[2/4] 原始图片已达到目标, 从 {n_raw} 张中抽样 {args.total} 张")
        indices = random.sample(range(n_raw), args.total)
        originals_img = [originals_img[i] for i in indices]
        originals_lbl = [originals_lbl[i] for i in indices]
    else:
        print(f"[2/4] 增强生成: {need} 张")
        print(f"      几何(旋80%+缩50%+剪30%) → 亮度对比度50% → 高斯噪声30%")
        for _ in range(need):
            idx = random.randrange(len(originals_img))
            img = originals_img[idx].copy()
            lbl = originals_lbl[idx]

            # 几何变换 (旋转/缩放/剪切, 标签同步)
            img, lbl = apply_geometric(img, lbl)

            # 亮度对比度 (像素级, 标签不变)
            if random.random() < 0.5:
                img = adjust_brightness_contrast(img)

            # 高斯噪声 (像素级, 标签不变)
            if random.random() < 0.3:
                img = add_gaussian_noise(img)

            augmented_img.append(img)
            augmented_lbl.append(lbl)
        print(f"  完成, 实际生成 {len(augmented_img)} 张")

    # 3. 合并、打乱、划分
    print(f"[3/4] 划分数据集")
    all_img = originals_img + augmented_img
    all_lbl = originals_lbl + augmented_lbl
    total = len(all_img)

    combined = list(zip(all_img, all_lbl))
    random.shuffle(combined)

    n_train = int(total * args.ratio)
    n_val = total - n_train

    train_img = [c[0] for c in combined[:n_train]]
    train_lbl = [c[1] for c in combined[:n_train]]
    val_img = [c[0] for c in combined[n_train:]]
    val_lbl = [c[1] for c in combined[n_train:]]
    print(f"  训练集: {n_train} 张, 验证集: {n_val} 张")

    # 4. 保存 YOLOv5 格式
    print(f"[4/4] 保存到 {args.output_dir}")
    if os.path.exists(args.output_dir):
        shutil.rmtree(args.output_dir)

    save_split(train_img, train_lbl, args.output_dir, "train", "train")
    save_split(val_img, val_lbl, args.output_dir, "val", "val")
    generate_dataset_yaml(args.output_dir)

    print(f"\n完成! 数据集已输出到: {args.output_dir}/")


if __name__ == "__main__":
    main()
