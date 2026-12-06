"""Makes the input for blending (warped images and masks) from a photo set.

Why we need this file
---------------------
Blending (Mohamed) needs the output of warp_to_canvas() (Zahra).
We wanted to test blending before Zahra was finished, so this file does this:

  1. If registration.py is ready, it uses Zahra's chain_homographies()
     and warp_to_canvas().
  2. If not (they still give NotImplementedError), it uses a TEMPORARY
     replacement below. It uses Mustafa's estimate_homography() and OpenCV's
     cv2.warpPerspective. OpenCV is ok here because this is only for testing,
     it is NOT part of the final pipeline.

The result is saved in results/ (git ignores this folder). So when we run the
blending experiments again we don't need to do the slow matching again.

How to run it (from the project folder):
    python experiments/blend_inputs.py data/set1
    python experiments/blend_inputs.py data/set1 --photos 2-6   # only photos 2..6

Note: on a flat (homography) canvas a set that turns too much doesn't fit.
The outer photos get stretched a lot. In set1 photo 1 becomes ~38000 px wide,
so we use photos 2-6 for the blending tests.
"""
import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from homography import estimate_homography  # noqa: E402
from utils import load_set  # noqa: E402
import registration  # noqa: E402

MAX_CANVAS_PIXELS = 40_000_000   # safety limit, stop if the canvas is way too big


# ------------------------------------ temporary replacement for Zahra's part
def standin_chain_homographies(images, backend="ours_lo"):
    """TEMPORARY replacement for registration.chain_homographies.

    The middle photo is the reference. For each photo i we want H_i with
    reference ~ H_i @ photo_i.
      * Two neighbour photos give  H(i -> i+1)  (or H(i -> i-1) on the right side)
      * We multiply them one after the other until we get to the reference
    """
    n = len(images)
    ref = n // 2
    Hs = [None] * n
    Hs[ref] = np.eye(3)
    # Photos left of the reference: i -> i+1 -> ... -> ref
    for i in range(ref - 1, -1, -1):
        H, _, _ = estimate_homography(images[i], images[i + 1], backend=backend)
        if H is None:
            raise RuntimeError(f"No homography between photo {i} and {i + 1}")
        Hs[i] = Hs[i + 1] @ H
    # Photos right of the reference: i -> i-1 -> ... -> ref
    for i in range(ref + 1, n):
        H, _, _ = estimate_homography(images[i], images[i - 1], backend=backend)
        if H is None:
            raise RuntimeError(f"No homography between photo {i} and {i - 1}")
        Hs[i] = Hs[i - 1] @ H
    Hs = [H / H[2, 2] for H in Hs]
    return Hs, ref


def standin_warp_to_canvas(images, Hs):
    """TEMPORARY replacement for registration.warp_to_canvas (uses OpenCV).

    1. Move the 4 corners of every photo with its H to see how big the canvas must be
    2. Shift everything (matrix T) so the canvas starts at (0, 0)
    3. Warp every photo, and warp a white "mask" image in the same way.
       So we know which canvas pixels belong to each photo.
    """
    corners = []
    for img, H in zip(images, Hs):
        h, w = img.shape[:2]
        c = np.float32([[0, 0], [w, 0], [w, h], [0, h]])[None]
        corners.append(cv2.perspectiveTransform(c, H)[0])
    corners = np.vstack(corners)
    x0, y0 = np.floor(corners.min(0)).astype(int)
    x1, y1 = np.ceil(corners.max(0)).astype(int)
    W, Hc = int(x1 - x0), int(y1 - y0)
    if W * Hc > MAX_CANVAS_PIXELS:
        raise RuntimeError(f"Canvas would be {W}x{Hc} pixels: too big. "
                           "The photos are probably too wide for one flat plane.")
    T = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], float)

    warped, masks = [], []
    for img, H in zip(images, Hs):
        M = T @ H
        warped.append(cv2.warpPerspective(img, M, (W, Hc), flags=cv2.INTER_LINEAR))
        white = np.full(img.shape[:2], 255, np.uint8)
        m = cv2.warpPerspective(white, M, (W, Hc), flags=cv2.INTER_NEAREST)
        masks.append(m > 0)
    return warped, masks


# ----------------------------------------------------------------------- main
def pick_photos(images, photos=None):
    """photos: None (all) or a text like "2-6" (1-based, both ends included)."""
    if not photos:
        return images
    first, last = (int(x) for x in photos.split("-"))
    return images[first - 1:last]


def make_blend_inputs(folder, backend="ours_lo", photos=None):
    """Return (warped_images, masks, source) for a folder of photos.
    source says which code produced them: "person2" or "standin"."""
    images = pick_photos(load_set(folder), photos)
    try:
        Hs, _ = registration.chain_homographies(images, backend=backend)
        warped, masks = registration.warp_to_canvas(images, Hs)
        return warped, masks, "person2"
    except NotImplementedError:
        Hs, _ = standin_chain_homographies(images, backend=backend)
        warped, masks = standin_warp_to_canvas(images, Hs)
        return warped, masks, "standin"


def cache_path(folder, out="results", photos=None):
    name = os.path.basename(os.path.normpath(folder))
    if photos:
        name += f"_photos{photos}"
    return os.path.join(out, f"blend_inputs_{name}.npz")


def load_blend_inputs(folder, out="results", backend="ours_lo", photos=None,
                      refresh=False):
    """Load the saved inputs from results/, or make (and save) them first."""
    path = cache_path(folder, out, photos)
    if os.path.exists(path) and not refresh:
        data = np.load(path)
        return list(data["warped"]), list(data["masks"]), str(data["source"])
    warped, masks, source = make_blend_inputs(folder, backend, photos)
    os.makedirs(out, exist_ok=True)
    np.savez(path, warped=np.stack(warped), masks=np.stack(masks), source=source)
    return warped, masks, source


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--backend", default="ours_lo")
    ap.add_argument("--photos", default=None, help='e.g. "2-6" (default: all)')
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    warped, masks, source = load_blend_inputs(args.folder, args.out, args.backend,
                                              args.photos, refresh=True)
    h, w = masks[0].shape
    print(f"{len(warped)} photos warped onto a {w}x{h} canvas (made by: {source})")
    print("Saved to", cache_path(args.folder, args.out, args.photos))


if __name__ == "__main__":
    main()
