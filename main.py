"""Uçtan uca panorama.

    python main.py data/set1 --blend multiband --backend ours
"""
import argparse
import os

import cv2

from utils import load_set
from registration import chain_homographies, warp_to_canvas
from blend import blend


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--backend", default="ours", choices=["ours", "ours_lo", "cv2_ransac", "magsac"])
    ap.add_argument("--blend", default="multiband", choices=["naive", "feather", "multiband"])
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    images = load_set(args.folder)
    Hs, ref = chain_homographies(images, backend=args.backend)        # Kişi 1 + 2
    warped, masks = warp_to_canvas(images, Hs)                         # Kişi 2
    pano = blend(warped, masks, method=args.blend)                     # Kişi 3

    os.makedirs(args.out, exist_ok=True)
    name = f"pano_{os.path.basename(os.path.normpath(args.folder))}_{args.backend}_{args.blend}.jpg"
    cv2.imwrite(os.path.join(args.out, name), pano)
    print("Kaydedildi:", os.path.join(args.out, name))


if __name__ == "__main__":
    main()
