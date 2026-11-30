"""Ortak yardımcılar (herkes kullanır)."""
import glob
import os

import cv2

MAX_SIDE = 1200  # SIFT hızı için görüntüleri küçült


def load_image(path, max_side=MAX_SIDE):
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(path)
    scale = max_side / max(img.shape[:2])
    if scale < 1:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return img


def load_set(folder, max_side=MAX_SIDE):
    """data/setX/ içindeki görüntüleri isim sırasıyla (soldan sağa) yükler."""
    exts = ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG")
    paths = sorted({p for e in exts for p in glob.glob(os.path.join(folder, e))})
    if not paths:
        raise FileNotFoundError(f"{folder} içinde görüntü yok")
    return [load_image(p, max_side) for p in paths]
