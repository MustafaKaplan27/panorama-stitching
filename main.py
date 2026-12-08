"""Uçtan uca panorama.

    python main.py data/set1 --blend multiband --backend ours_lo --warp cylindrical
"""
import argparse
import os
import time

import cv2

from utils import load_set
from registration import register
from blend import blend


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--backend", default="ours", choices=["ours", "ours_lo", "cv2_ransac", "magsac"])
    ap.add_argument("--blend", default="multiband", choices=["naive", "average", "feather", "multiband"])
    ap.add_argument("--gain", action="store_true", help="blend öncesi gain compensation")
    ap.add_argument("--warp", default="plane", choices=["plane", "cylindrical"])
    ap.add_argument("--ref", type=int, default=None, help="referans görüntü (varsayılan: orta)")
    ap.add_argument("--focal", type=float, default=None, help="silindirik warp için f (piksel); verilmezse kestirilir")
    ap.add_argument("--interp", default="bilinear", choices=["bilinear", "nearest"])
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    images = load_set(args.folder)
    t0 = time.time()
    warped, masks, info = register(images, warp=args.warp, backend=args.backend,   # Kişi 1 + 2
                                   ref_index=args.ref, focal=args.focal, interp=args.interp)
    t1 = time.time()
    pano = blend(warped, masks, method=args.blend, gain=args.gain)                 # Kişi 3
    t2 = time.time()

    print(f"{len(images)} görüntü, referans = {info['ref']}, canvas = {info['canvas']}"
          + (f", f = {info['focal']:.0f} px" if "focal" in info else ""))
    print(f"kayıt + warping: {t1 - t0:.1f} s, blending: {t2 - t1:.1f} s")

    os.makedirs(args.out, exist_ok=True)
    set_name = os.path.basename(os.path.normpath(args.folder))
    name = f"pano_{set_name}_{args.warp}_{args.backend}_{args.blend}{'_gain' if args.gain else ''}.jpg"
    cv2.imwrite(os.path.join(args.out, name), pano)
    print("Kaydedildi:", os.path.join(args.out, name))


if __name__ == "__main__":
    main()
