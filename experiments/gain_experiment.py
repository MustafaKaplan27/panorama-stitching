"""Gain compensation experiment (Mohamed).

What it does:
  1. Real photos: computes our gains and OpenCV's gains (OpenCV only to compare)
  2. Measures the brightness difference in the overlaps before and after
  3. Stress test: makes one photo darker on purpose (like the camera changed
     its exposure a lot) and checks if the gains fix it
  4. Saves the panorama without and with gain compensation, one above the other.
     Tip: use --method naive to SEE the brightness steps. Feather spreads a
     brightness step over a big area so you can't see it well.

How to run it (from the project folder):
    python experiments/gain_experiment.py data/set1 --photos 2-6
    python experiments/gain_experiment.py data/set1 --photos 2-6 --darken 4 --factor 0.6 --method naive
    python experiments/gain_experiment.py data/set2 --method naive --per-channel

The pictures go to results/gain/ (git ignores results/).
"""
import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from blend import apply_gains, blend, compute_gains, overlap_statistics  # noqa: E402
from blend_compare import crop_to_content  # noqa: E402
from blend_inputs import load_blend_inputs  # noqa: E402


def overlap_mismatch(warped, masks):
    """Mean brightness difference between two photos in their overlap
    (grey levels 0..255). Big overlaps count more. 0 = same brightness."""
    N_ij, I_ij = overlap_statistics(warped, masks)
    n = len(N_ij)
    diffs = [abs(I_ij[i, j] - I_ij[j, i]) for i in range(n) for j in range(i + 1, n)
             if N_ij[i, j] > 0]
    weights = [N_ij[i, j] for i in range(n) for j in range(i + 1, n) if N_ij[i, j] > 0]
    return float(np.average(diffs, weights=weights))


def opencv_gains(warped, masks):
    """OpenCV's gain compensation, ONLY to compare with ours."""
    comp = cv2.detail.ExposureCompensator_createDefault(cv2.detail.ExposureCompensator_GAIN)
    comp.feed(corners=[(0, 0)] * len(warped),
              images=[cv2.UMat(im) for im in warped],
              masks=[cv2.UMat(mk.astype(np.uint8) * 255) for mk in masks])
    return np.array([g.ravel()[0] for g in comp.getMatGains()])


def run(name, warped, masks, union, out_dir, first_photo, method="feather",
        per_channel=False):
    print(f"\n=== {name} ===")
    ours = compute_gains(warped, masks)
    theirs = opencv_gains(warped, masks)
    print("photo   our gain   OpenCV gain   (both scaled so the first photo = 1.000)")
    for k, (g1, g2) in enumerate(zip(ours / ours[0], theirs / theirs[0])):
        print(f"  {first_photo + k:2d}     {g1:7.3f}      {g2:7.3f}")
    if per_channel:
        # One gain for each colour channel, this also fixes colour (white balance) differences
        ours_c = compute_gains(warped, masks, per_channel=True)
        print("per-channel gains (B, G, R), scaled so the first photo = 1.000:")
        for k, g in enumerate(ours_c / ours_c[0]):
            print(f"  {first_photo + k:2d}     " + "  ".join(f"{v:6.3f}" for v in g))
        fixed = apply_gains(warped, masks, ours_c)
        name += "_per_channel"
    else:
        fixed = apply_gains(warped, masks, ours)
    before, after = overlap_mismatch(warped, masks), overlap_mismatch(fixed, masks)
    print(f"brightness mismatch in overlaps: before {before:5.2f}  ->  after {after:5.2f}"
          "  (grey levels, 0 = perfect)")
    panos = []
    for label, imgs in [("no gain", warped), ("with gain", fixed)]:
        pano = crop_to_content(blend(imgs, masks, method=method), union)
        cv2.putText(pano, f"{method}, {label}", (40, 150), cv2.FONT_HERSHEY_SIMPLEX,
                    4, (0, 0, 255), 10)
        panos.append(pano)
    path = os.path.join(out_dir, f"{name}_{method}_before_after.jpg")
    cv2.imwrite(path, np.vstack(panos), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print("saved", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--photos", default=None, help='e.g. "2-6" (default: all)')
    ap.add_argument("--darken", type=int, default=None,
                    help="photo number (as in the folder) to make darker for the stress test")
    ap.add_argument("--factor", type=float, default=0.7, help="brightness factor for --darken")
    ap.add_argument("--method", default="feather", help="blending method for the pictures")
    ap.add_argument("--per-channel", action="store_true",
                    help="one gain per colour channel (also fixes colour shifts)")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    warped, masks, _ = load_blend_inputs(args.folder, args.out, photos=args.photos)
    union = np.any(np.stack(masks), axis=0)
    first = int(args.photos.split("-")[0]) if args.photos else 1
    out_dir = os.path.join(args.out, "gain")
    os.makedirs(out_dir, exist_ok=True)
    tag = os.path.basename(os.path.normpath(args.folder))

    run(f"{tag}_real", warped, masks, union, out_dir, first, args.method, args.per_channel)

    if args.darken is not None:
        k = args.darken - first
        dark = [im.copy() for im in warped]
        dark[k] = np.clip(dark[k].astype(np.float64) * args.factor, 0, 255).astype(np.uint8)
        print(f"\n(photo {args.darken} made {args.factor:.0%} as bright; ideal gain for it "
              f"is about {1 / args.factor:.3f} relative to the others)")
        run(f"{tag}_darkened{args.darken}", dark, masks, union, out_dir, first, args.method,
            args.per_channel)

        # See how sigma_g (how strong the gains are pulled to 1) changes the result
        print(f"\nsigma_g sweep (gain found for photo {args.darken}; ideal ~{1 / args.factor:.3f}):")
        for sg in [0.05, 0.1, 0.2, 0.5, 1.0]:
            g = compute_gains(dark, masks, sigma_g=sg)
            print(f"  sigma_g = {sg:4.2f}  ->  gain {g[k] / g[0]:.3f}")


if __name__ == "__main__":
    main()
