"""Grup 5'in eşleşmeleri ile bizim homografi kestirimimiz (Kişi 1 - Geometri).

Grup 5 eşleşmeleri bulup CSV olarak verir; biz RANSAC ile H'yi kestiririz.
Her CSV için dört yöntem çalıştırılır, inlier oranı ve inlier'ların ileri
yönlü yeniden izdüşüm hatası (RMSE) yazılır, bir de hizalama kontrolü
görseli kaydedilir.

Kullanım:
    python experiments/group5_matches.py data/grup5 --out results/grup5
Çıktılar: <out>/tablo.md, <out>/overlay_<çift>.jpg
"""
import argparse
import glob
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from features import load_matches_csv  # noqa: E402
from homography import find_homography, transfer_error  # noqa: E402
from pairwise_demo import quick_overlay  # noqa: E402

BACKENDS = {"Bizim RANSAC": "ours", "Bizim LO-RANSAC": "ours_lo",
            "OpenCV RANSAC": "cv2_ransac", "MAGSAC": "magsac"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", help="Grup 5'in CSV ve görüntülerinin olduğu klasör")
    ap.add_argument("--out", default="results/grup5")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    names = list(BACKENDS)
    rows = []
    for path in sorted(glob.glob(os.path.join(args.folder, "*.csv"))):
        pair = os.path.basename(path)[:-4]
        src, dst, _, img1, img2 = load_matches_csv(path)

        cells = []
        for name, backend in BACKENDS.items():
            H, mask = find_homography(src, dst, backend, thresh=4.0, seed=0)
            err = transfer_error(H, src, dst)[mask]
            cells.append(f"{100 * mask.mean():.0f}% / {np.sqrt(np.mean(err ** 2)):.2f}")
            if backend == "ours_lo":
                # Hizalama kontrolü: img1'i img2'nin üzerine bük ve bindir
                a = cv2.imread(os.path.join(args.folder, img1))
                b = cv2.imread(os.path.join(args.folder, img2))
                cv2.imwrite(os.path.join(args.out, f"overlay_{pair}.jpg"), quick_overlay(a, b, H))
        rows.append(f"| {pair} | {len(src)} | " + " | ".join(cells) + " |")
        print(rows[-1])

    table = (f"# Grup 5 eşleşmeleri — {args.folder}\n\n"
             f"Eşik 4 px. Hücreler: inlier oranı / inlier RMSE (px, ileri yönlü hata)\n\n"
             f"| Çift | Eşleşme | " + " | ".join(names) + " |\n"
             f"|---|---|" + "---|" * len(names) + "\n" + "\n".join(rows) + "\n")
    path = os.path.join(args.out, "tablo.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write(table)
    print("Kaydedildi:", path)


if __name__ == "__main__":
    main()
