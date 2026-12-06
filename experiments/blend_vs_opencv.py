"""Our blending compared with OpenCV's blending functions (Mohamed).

We use OpenCV here ONLY to compare (instructor's rule).
Both multi-band versions get the same seams (ours). So we compare only
the blending and not how the seams are chosen.

Numbers for each method:
  time             : seconds
  artificial edges : seams that the blending MADE. In the overlaps we count the
                     pixels where the jump to the next pixel is more than 5 grey
                     levels stronger than in ALL the original photos there
                     (per 10,000 overlap pixels, 0 = none). This works for every
                     method, it doesn't matter where its seams are.
  sharpness        : how much detail is still there in the overlaps, compared
                     with the original photos (1.00 = same, lower = blurry or ghosts)
  vs OpenCV        : PSNR in dB between our result and OpenCV's for the same
                     method (higher = more similar, above ~35 dB you can't see a difference)

How to run it (from the project folder):
    python experiments/blend_vs_opencv.py data/set1 --photos 2-6 --zoom 2700,950,600,600
    python experiments/blend_vs_opencv.py data/set2

The pictures go to results/opencv/ (git ignores results/).
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from blend import blend, seam_masks  # noqa: E402
from blend_compare import crop_to_content  # noqa: E402
from blend_inputs import load_blend_inputs  # noqa: E402


# ------------------------------------------------------------ OpenCV (reference)
def opencv_blend(warped, masks, kind, levels=5):
    """Runs OpenCV's FeatherBlender or MultiBandBlender (only to compare).
    kind "feather"  : gets the normal masks, OpenCV makes its own distance weights
                      (default sharpness 0.02 = the fade is ~50 px wide)
    kind "multiband": gets our seam masks and the same number of bands as ours"""
    H, W = masks[0].shape
    if kind == "feather":
        blender = cv2.detail_FeatherBlender(sharpness=0.02)
        use_masks = masks
    else:
        blender = cv2.detail_MultiBandBlender(try_gpu=0, num_bands=levels)
        use_masks = seam_masks(masks)
    blender.prepare((0, 0, W, H))
    for img, mk in zip(warped, use_masks):
        blender.feed(img.astype(np.int16), mk.astype(np.uint8) * 255, (0, 0))
    result, _ = blender.blend(None, None)
    out = np.clip(result, 0, 255).astype(np.uint8)
    out[~np.any(np.stack(masks), axis=0)] = 0
    return out


# ------------------------------------------------------------------- measures
def _gray(img):
    return np.asarray(img, dtype=np.float32).mean(axis=2)


def _overlap(masks):
    """Pixels covered by 2 or more photos."""
    return np.sum(np.stack(masks), axis=0) >= 2


def artificial_edges(pano, warped, masks, threshold=5):
    """Overlap pixels (per 10,000) with an extra jump that none of the original photos has."""
    overlap = _overlap(masks)
    totals = []
    for axis in (0, 1):                                  # vertical and horizontal jumps
        jump = np.abs(np.diff(_gray(pano), axis=axis))
        best = np.zeros_like(jump)
        for img, mk in zip(warped, masks):
            inside = mk[1:, :] & mk[:-1, :] if axis == 0 else mk[:, 1:] & mk[:, :-1]
            j = np.abs(np.diff(_gray(img), axis=axis))
            best[inside] = np.maximum(best[inside], j[inside])
        area = overlap[1:, :] & overlap[:-1, :] if axis == 0 else overlap[:, 1:] & overlap[:, :-1]
        totals.append(np.clip(jump - best, 0, None)[area])
    return float((np.concatenate(totals) > threshold).mean() * 1e4)


def detail(img):
    """How much detail each pixel has: |Laplacian| (4 neighbours) of the gray image."""
    g = _gray(img)
    lap = np.zeros_like(g)
    lap[1:-1, 1:-1] = np.abs(4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1]
                             - g[1:-1, :-2] - g[1:-1, 2:])
    return lap


def overlap_sharpness(pano, warped, masks):
    """Detail in the overlaps divided by the mean detail of the photos there."""
    overlap = _overlap(masks)
    for mk in masks:                                     # stay away from photo borders
        overlap &= ~(mk & ~_shrink(mk, 6))
    ref_sum = np.zeros(overlap.shape, np.float64)
    ref_count = np.zeros(overlap.shape, np.float64)
    for img, mk in zip(warped, masks):
        ref_sum[mk] += detail(img)[mk]
        ref_count[mk] += 1
    reference = ref_sum[overlap] / ref_count[overlap]
    return detail(pano)[overlap].sum() / reference.sum()


def _shrink(mask, r):
    m = mask.copy()
    for _ in range(r):
        m[1:, :] &= mask[:-1, :]
        m[:-1, :] &= mask[1:, :]
        m[:, 1:] &= mask[:, :-1]
        m[:, :-1] &= mask[:, 1:]
        mask = m.copy()
    return m


def psnr(a, b, union):
    err = np.mean((a[union].astype(np.float64) - b[union].astype(np.float64)) ** 2)
    return 10 * np.log10(255 ** 2 / err) if err > 0 else float("inf")


# ----------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--photos", default=None, help='e.g. "2-6" (default: all)')
    ap.add_argument("--zoom", default=None, help='close-up "x,y,w,h" in the cropped panorama')
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    warped, masks, source = load_blend_inputs(args.folder, args.out, photos=args.photos)
    union = np.any(np.stack(masks), axis=0)
    tag = os.path.basename(os.path.normpath(args.folder))
    if args.photos:
        tag += f"_photos{args.photos}"
    out_dir = os.path.join(args.out, "opencv")
    os.makedirs(out_dir, exist_ok=True)
    print(f"{tag}: {len(warped)} photos, canvas {union.shape[1]}x{union.shape[0]} "
          f"(made by: {source})\n")

    runs = [("naive (ours)", lambda: blend(warped, masks, "naive")),
            ("feather (ours)", lambda: blend(warped, masks, "feather")),
            ("feather (OpenCV)", lambda: opencv_blend(warped, masks, "feather")),
            ("multiband (ours)", lambda: blend(warped, masks, "multiband")),
            ("multiband (OpenCV)", lambda: opencv_blend(warped, masks, "multiband"))]
    panos = {}
    print("| method | time (s) | artificial edges | overlap sharpness | PSNR vs OpenCV (dB) |")
    print("|---|---|---|---|---|")
    for name, run in runs:
        t = time.time()
        pano = run()
        secs = time.time() - t
        panos[name] = pano
        cv2.imwrite(os.path.join(out_dir, f"{tag}_{name.replace(' ', '_').replace('(', '').replace(')', '')}.jpg"),
                    crop_to_content(pano, union), [cv2.IMWRITE_JPEG_QUALITY, 92])
        method = name.split()[0]
        cmp = ""
        if name.endswith("(OpenCV)"):
            cmp = f"{psnr(panos[f'{method} (ours)'], pano, union):.1f}"
        print(f"| {name} | {secs:.1f} | {artificial_edges(pano, warped, masks):.1f} | "
              f"{overlap_sharpness(pano, warped, masks):.2f} | {cmp} |")

    if args.zoom:
        x, y, w, h = (int(v) for v in args.zoom.split(","))
        pieces = []
        for name, pano in panos.items():
            piece = crop_to_content(pano, union)[y:y + h, x:x + w].copy()
            cv2.putText(piece, name, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
            pieces.append(piece)
        path = os.path.join(out_dir, f"{tag}_zoom.jpg")
        cv2.imwrite(path, np.hstack(pieces))
        print("\nclose-up saved to", path)


if __name__ == "__main__":
    main()
