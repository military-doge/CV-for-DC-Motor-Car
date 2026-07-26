"""
数据增强与数据集整理脚本
用法: python augment_data.py --total 400 --ratio 0.8

从 raw_data/ 读取已标注的原图，随机增强后按比例划分为训练集和验证集，
直接输出 YOLOv5 格式的 dataset/ 目录。
"""

import os
import cv2
import numpy as np
import random
import argparse
import shutil
from glob import glob


def parse_args():
    parser = argparse.ArgumentParser(description="数据增强与数据集整理")
    parser.add_argument("--total", type=int, default=1000, help="增强后的目标总图片数")
    parser.add_argument("--ratio", type=float, default=0.8, help="训练集比例 (默认 0.8)")
    parser.add_argument("--raw_dir", type=str, default=r"./raw_data")
    parser.add_argument("--output_dir", type=str, default=r"./dataset")
    return parser.parse_args()


def load_data(raw_dir):
    """加载原始图片及其对应的 .txt 标注文件（跳过 .json）"""
    paths = []
    for ext in ["*.jpg", "*.JPG", "*.png", "*.PNG", "*.bmp", "*.BMP"]:
        paths.extend(glob(os.path.join(raw_dir, ext)))
    paths = sorted(set(paths))

    data = []
    for p in paths:
        txt_path = os.path.splitext(p)[0] + ".txt"
        if os.path.exists(txt_path):
            img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
            if img is not None:
                with open(txt_path, "r") as f:
                    label = f.read()
                data.append((img, label))
    if not data:
        raise FileNotFoundError(f"未在 {raw_dir} 中找到可读图片及对应的 .txt 标注文件")
    return data


def augment_image(img):
    """对单张图片随机应用一种增强，返回 (增强后图片, 增强类型)"""
    h, w = img.shape
    aug_type = random.randint(0, 8)

    if aug_type == 0:            # 水平翻转
        return cv2.flip(img, 1), "hflip"

    elif aug_type == 1:          # 垂直翻转
        return cv2.flip(img, 0), "vflip"

    elif aug_type == 2:          # 旋转 (0~360°)
        angle = random.uniform(0, 360)
        M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_CONSTANT), "rotate"

    elif aug_type == 3:          # 亮度调整
        alpha = random.uniform(0.6, 1.4)
        beta = random.randint(-30, 30)
        return cv2.convertScaleAbs(img, alpha=alpha, beta=beta), "none"

    elif aug_type == 4:          # 高斯模糊
        k = random.choice([3, 5])
        return cv2.GaussianBlur(img, (k, k), 0), "none"

    elif aug_type == 5:          # 锐化
        kernel = np.array([[0, -1, 0],
                           [-1, 5, -1],
                           [0, -1, 0]], np.float32)
        return cv2.filter2D(img, -1, kernel), "none"

    elif aug_type == 6:          # 平移
        tx = random.randint(-w // 8, w // 8)
        ty = random.randint(-h // 8, h // 8)
        M = np.float32([[1, 0, tx], [0, 1, ty]])
        return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_CONSTANT), "none"

    elif aug_type == 7:          # 高斯噪声
        noise = np.random.randn(h, w) * random.randint(5, 25)
        noisy = img.astype(np.float32) + noise
        return np.clip(noisy, 0, 255).astype(np.uint8), "none"

    else:                         # 对比度拉伸
        low = np.percentile(img, random.randint(1, 5))
        high = np.percentile(img, random.randint(95, 99))
        stretched = np.clip((img.astype(np.float32) - low) * 255 / (high - low + 1e-6), 0, 255)
        return stretched.astype(np.uint8), "none"


def transform_label(label, aug_type):
    """根据增强类型调整 YOLO 标签坐标"""
    if aug_type == "none":
        return label
    lines = []
    for line in label.strip().split("\n"):
        if not line.strip():
            continue
        parts = line.split()
        cls = parts[0]
        cx, cy, w, h = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
        if aug_type == "hflip":
            cx = 1.0 - cx
        elif aug_type == "vflip":
            cy = 1.0 - cy
        # rotate: 坐标不变（近似）
        lines.append(f"{cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    return "\n".join(lines) + "\n"


def generate_dataset_yaml(output_dir):
    """生成 dataset.yaml"""
    yaml_path = os.path.join(output_dir, "dataset.yaml")
    train_img_dir = os.path.join(output_dir, "train", "images").replace(os.sep, "/")
    val_img_dir = os.path.join(output_dir, "val", "images").replace(os.sep, "/")
    with open(yaml_path, "w") as f:
        f.write(f"train: {train_img_dir}\n")
        f.write(f"val: {val_img_dir}\n")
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

    # 1. 加载原始数据（图片 + 标注）
    print(f"[1/4] 加载原始数据: {args.raw_dir}")
    raw_data = load_data(args.raw_dir)
    n_raw = len(raw_data)
    print(f"  已标注图片: {n_raw} 张")

    originals_img = [d[0] for d in raw_data]
    originals_lbl = [d[1] for d in raw_data]

    # 2. 增强
    need = args.total - n_raw
    augmented_img, augmented_lbl = [], []
    if need <= 0:
        print(f"[2/4] 原始图片已达到目标, 从 {n_raw} 张中抽样 {args.total} 张")
        indices = random.sample(range(n_raw), args.total)
        originals_img = [originals_img[i] for i in indices]
        originals_lbl = [originals_lbl[i] for i in indices]
    else:
        print(f"[2/4] 增强生成: {need} 张")
        for _ in range(need):
            idx = random.randrange(len(originals_img))
            aug_img, aug_type = augment_image(originals_img[idx])
            aug_label = transform_label(originals_lbl[idx], aug_type)
            augmented_img.append(aug_img)
            augmented_lbl.append(aug_label)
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
    val_img   = [c[0] for c in combined[n_train:]]
    val_lbl   = [c[1] for c in combined[n_train:]]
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
