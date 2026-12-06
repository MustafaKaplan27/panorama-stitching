"""Compares the blending methods on the same warped photos (Mohamed).

For every method it saves the full panorama. It also saves a picture of the
feather weights, so you can see how each photo fades out at its border.

How to run it (from the project folder):
    python experiments/blend_inputs.py data/set1 --photos 2-6     # only once
    python experiments/blend_compare.py data/set1 --photos 2-6
    # also save one close up with all methods next to each other:
    python experiments/blend_compare.py data/set1 --photos 2-6 --zoom 1100,250,500,500
    # with gain compensation before blending (on | per_channel):
    python experiments/blend_compare.py data/set2 --gain per_channel

The pictures go to results/blend/ (git ignores results/).
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from blend import blend, feather_weights  # noqa: E402
from blend_inputs import load_blend_inputs  # noqa: E402

METHODS = ["naive", "average", "feather", "multiband"]


def crop_to_content(img, union_mask):
    """Cut away the empty black area around the panorama."""
    ys, xs = np.nonzero(union_mask)
    return img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def weights_picture(masks):
    """Colour picture of the feather weights. Every photo has one colour and
    the brightness shows how much this photo is used in the final pixel."""
    w = feather_weights(masks)
    share = w / np.maximum(w.sum(0), 1e-9)                  # (N, H, W), adds up to 1
    # Fixed colours that are easy to tell apart (BGR order because OpenCV saves BGR)
    palette = np.array([[60, 60, 230], [60, 200, 60], [230, 120, 40],
                        [40, 210, 230], [200, 60, 200], [230, 230, 60],
                        [150, 150, 150], [40, 120, 230]], dtype=np.float64)
    colours = palette[np.arange(len(masks)) % len(palette)]
    pic = np.einsum("nhw,nc->hwc", share, colours)
    return np.clip(pic, 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--photos", default=None, help='e.g. "2-6" (default: all)')
    ap.add_argument("--methods", nargs="+", default=METHODS)
    ap.add_argument("--gain", default="off", choices=["off", "on", "per_channel"],
                    help="gain compensation before blending")
    ap.add_argument("--zoom", default=None,
                    help='close-up "x,y,w,h" in the cropped panorama (pixels)')
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    warped, masks, source = load_blend_inputs(args.folder, args.out, photos=args.photos)
    print(f"Input: {len(warped)} photos, canvas {masks[0].shape[1]}x{masks[0].shape[0]}"
          f" (made by: {source})")
    union = np.any(np.stack(masks), axis=0)

    out_dir = os.path.join(args.out, "blend")
    os.makedirs(out_dir, exist_ok=True)
    tag = os.path.basename(os.path.normpath(args.folder))
    if args.photos:
        tag += f"_photos{args.photos}"
    gain = {"off": False, "on": True, "per_channel": "per_channel"}[args.gain]
    if gain:
        tag += f"_gain{'' if gain is True else '_per_channel'}"

    zooms = []
    for method in args.methods:
        t = time.time()
        pano = crop_to_content(blend(warped, masks, method=method, gain=gain), union)
        secs = time.time() - t
        path = os.path.join(out_dir, f"{tag}_{method}.jpg")
        cv2.imwrite(path, pano, [cv2.IMWRITE_JPEG_QUALITY, 92])
        print(f"{method:10s} {secs:6.2f} s  ->  {path}")
        if args.zoom:
            x, y, w, h = (int(v) for v in args.zoom.split(","))
            piece = pano[y:y + h, x:x + w].copy()
            cv2.putText(piece, method, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2,
                        (0, 0, 255), 3)
            zooms.append(piece)

    if zooms:
        path = os.path.join(out_dir, f"{tag}_zoom_{args.zoom.replace(',', '_')}.jpg")
        cv2.imwrite(path, np.hstack(zooms))
        print(f"{'zoom':10s}            ->  {path}")

    path = os.path.join(out_dir, f"{tag}_feather_weights.jpg")
    cv2.imwrite(path, crop_to_content(weights_picture(masks), union))
    print(f"{'weights':10s}            ->  {path}")


if __name__ == "__main__":
    main()
