"""İki fotoğraf arasında homografi: eşleşme görseli + hızlı hizalama kontrolü.

Kullanım:
    python experiments/pairwise_demo.py data/set1/01.jpg data/set1/02.jpg
Çıktılar results/ klasörüne: matches_<backend>.png, overlay_<backend>.png
"""
import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from homography import estimate_homography, draw_inlier_matches  # noqa: E402
from utils import load_image  # noqa: E402


def quick_overlay(img_src, img_dst, H):
    """Sadece kontrol amaçlı: src'yi dst düzlemine büküp yarı saydam bindirir.
    (Asıl warping/blending 2. ve 3. kişinin işi.)"""
    h, w = img_dst.shape[:2]
    corners = np.float32([[0, 0], [img_src.shape[1], 0],
                          [img_src.shape[1], img_src.shape[0]], [0, img_src.shape[0]]])
    all_pts = np.vstack([cv2.perspectiveTransform(corners[None], H)[0],
                         [[0, 0], [w, 0], [w, h], [0, h]]])
    x0, y0 = np.floor(all_pts.min(0)).astype(int)
    x1, y1 = np.ceil(all_pts.max(0)).astype(int)
    T = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], float)
    size = (x1 - x0, y1 - y0)
    a = cv2.warpPerspective(img_src, T @ H, size)
    b = cv2.warpPerspective(img_dst, T, size)
    both = (a.sum(2) > 0) & (b.sum(2) > 0)
    out = np.maximum(a, b)
    out[both] = (0.5 * a[both] + 0.5 * b[both]).astype(np.uint8)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    img_src, img_dst = load_image(args.src), load_image(args.dst)
    for backend in ["ours", "ours_lo", "cv2_ransac", "magsac"]:
        H, mask, info = estimate_homography(img_src, img_dst, backend=backend)
        n_in = int(mask.sum()) if len(mask) else 0
        print(f"{backend:11s} eşleşme={info['n_matches']:4d}  inlier={n_in:4d}  "
              f"oran={n_in / max(info['n_matches'], 1):.2f}")
        if H is None:
            print("  -> homografi bulunamadı (örtüşme yetersiz olabilir)")
            continue
        cv2.imwrite(os.path.join(args.out, f"matches_{backend}.png"),
                    draw_inlier_matches(img_src, img_dst, info, mask))
        cv2.imwrite(os.path.join(args.out, f"overlay_{backend}.png"),
                    quick_overlay(img_src, img_dst, H))
    print("Çıktılar:", args.out)


if __name__ == "__main__":
    main()
