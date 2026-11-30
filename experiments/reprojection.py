"""Gerçek fotoğraf çiftlerinde yeniden izdüşüm (reprojection) hatası (Kişi 1 - Geometri).

Bir sette ardışık her çift (01-02, 02-03, ...) için tüm yöntemlerle H bulunur ve
ileri yönlü hata e_i = ||dst_i - H(src_i)|| hesaplanır. İki ölçü verilir:

  1) Kendi inlier'ları üzerinde RMSE: her yöntem kendi seçtiği inlier'larda.
     (Adil değil: eşiği sıkı olan yöntem doğal olarak düşük hata görür.)
  2) Ortak inlier'lar üzerinde RMSE: TÜM yöntemlerin inlier saydığı eşleşmeler.
     Aynı nokta kümesinde karşılaştırma yapar; ancak bu küme pratikte en sıkı
     eşikli yöntemin (bizim simetrik hata) inlier'larına çok yakındır ve bizim H
     bu noktalara en küçük karelerle oturtulduğu için hafifçe bizim lehimizedir.

Kullanım:
    python experiments/reprojection.py data/set1 --out results/set1
Çıktı: <out>/reprojection.md
"""
import argparse
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from features import detect_and_describe, match_features, matched_points  # noqa: E402
from homography import find_homography, transfer_error  # noqa: E402
from utils import load_image  # noqa: E402

BACKENDS = {"Bizim RANSAC": "ours", "Bizim LO-RANSAC": "ours_lo",
            "OpenCV RANSAC": "cv2_ransac", "MAGSAC": "magsac"}


def rmse(err):
    return float(np.sqrt(np.mean(err ** 2))) if len(err) else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    paths = sorted(glob.glob(os.path.join(args.folder, "*.jpg")))
    images = [load_image(p) for p in paths]
    names = list(BACKENDS)
    rows_own, rows_common = [], []

    for i in range(len(images) - 1):
        pair = f"{i + 1:02d}-{i + 2:02d}"
        # Eşleşmeler bir kez bulunur, tüm yöntemler aynı eşleşmeleri kullanır
        k1, d1 = detect_and_describe(images[i])
        k2, d2 = detect_and_describe(images[i + 1])
        src, dst = matched_points(k1, k2, match_features(d1, d2))

        errs, masks = {}, {}
        for name, backend in BACKENDS.items():
            H, mask = find_homography(src, dst, backend, thresh=4.0, seed=0)
            errs[name], masks[name] = transfer_error(H, src, dst), mask

        common = np.logical_and.reduce([masks[n] for n in names])
        rows_own.append(f"| {pair} | {len(src)} | " + " | ".join(
            f"{masks[n].sum()} / {rmse(errs[n][masks[n]]):.2f}" for n in names) + " |")
        rows_common.append(f"| {pair} | {common.sum()} | " + " | ".join(
            f"{rmse(errs[n][common]):.3f}" for n in names) + " |")
        print(pair, "ortak inlier:", common.sum(), " ".join(
            f"{n}={rmse(errs[n][common]):.3f}" for n in names))

    head = " | ".join(names)
    sep = "---|" * len(names)
    text = (f"# Yeniden izdüşüm hatası — {args.folder}\n\n"
            f"**Kendi inlier'ları: inlier sayısı / RMSE (px)**\n\n"
            f"| Çift | Eşleşme | {head} |\n|---|---|{sep}\n" + "\n".join(rows_own) +
            f"\n\n**Ortak inlier'lar üzerinde RMSE (px)**\n\n"
            f"| Çift | Ortak inlier | {head} |\n|---|---|{sep}\n" + "\n".join(rows_common) + "\n")
    path = os.path.join(args.out, "reprojection.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    print("Kaydedildi:", path)


if __name__ == "__main__":
    main()
