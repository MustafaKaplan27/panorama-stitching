"""Blending (Mohamed)

Input comes from warp_to_canvas (Zahra):
    warped_images : N images (H, W, 3) uint8, all have the canvas size, black where the photo is not
    masks         : N bool arrays (H, W), True where the photo is on the canvas
Output is one panorama (H, W, 3) uint8

Methods from simple to best:
    naive     - every photo is pasted on top of the others (hard seams)
    average   - normal average in the overlaps
    feather   - weighted average, the weight goes down to 0 at the border of each photo
    multiband - Laplacian pyramid blending (not done yet)

We wrote all the algorithms with numpy. OpenCV is only used in the tests and experiments.
"""
import numpy as np


def blend(warped_images, masks, method="multiband"):
    """Main function, main.py calls this.
    method: "naive" | "average" | "feather" | "multiband"
    """
    if method == "naive":
        return naive_blend(warped_images, masks)
    if method == "average":
        return average_blend(warped_images, masks)
    if method == "feather":
        return feather_blend(warped_images, masks)
    if method == "multiband":
        return multiband_blend(warped_images, masks)
    raise ValueError(f"Unknown blend method: {method}")


def _to_float_stack(warped_images, masks):
    """Images as one float64 array (N, H, W, C) and masks as one bool array (N, H, W).
    A gray image gets a channel axis."""
    imgs = np.stack([np.asarray(im, dtype=np.float64) for im in warped_images])
    if imgs.ndim == 3:                      # gray images, add a channel axis
        imgs = imgs[..., None]
    m = np.stack([np.asarray(mk, dtype=bool) for mk in masks])
    if imgs.shape[:3] != m.shape:
        raise ValueError(f"Images {imgs.shape[:3]} and masks {m.shape} "
                         "must have the same (N, H, W) size")
    return imgs, m


def _to_uint8(img, like):
    """Round, keep values in 0..255, and remove the channel axis again for gray images."""
    out = np.clip(np.rint(img), 0, 255).astype(np.uint8)
    if np.asarray(like).ndim == 2:
        out = out[..., 0]
    return out


def weighted_average(imgs, weights):
    """result(x) = sum_i w_i(x) * I_i(x) / sum_i w_i(x)

    imgs (N, H, W, C) and weights (N, H, W). Pixels with weight 0 stay black.
    """
    w = weights[..., None]                          # (N, H, W, 1) same as the channels
    total = w.sum(axis=0)
    out = (w * imgs).sum(axis=0)
    covered = total[..., 0] > 0
    out[covered] /= total[covered]
    return out


# ------------------------------------------------------------ distance transform
def distance_transform(mask):
    """Distance from each True pixel to the closest False pixel (0 outside the photo).

    Two pass "chamfer" method with 8 neighbours. A straight step is 1 and a
    diagonal step is sqrt(2). First pass goes top to bottom, second pass bottom
    to top. The result is max ~8% bigger than the exact distance.
    Speed trick: in one row  d[j] = min(d[j], d[j-1] + 1)  is the same as
    j + running_min(d - j), and numpy does this in one call (np.minimum.accumulate).

    The canvas edge is also a border.
    mask: (H, W) or (N, H, W) bool. Returns float64 with the same shape.
    """
    mask = np.asarray(mask, dtype=bool)
    single = mask.ndim == 2
    if single:
        mask = mask[None]
    n, h, w = mask.shape
    diag = np.sqrt(2.0)
    big = float(h + w)                      # bigger than any real distance

    d = np.where(mask, big, 0.0)
    cols = np.arange(w, dtype=np.float64)
    # distance to the canvas edge
    edge_left = cols + 1.0
    edge_right = w - cols

    def sweep_left_to_right(row):
        # row[j] = min over k <= j of row[k] + (j - k)
        return cols + np.minimum.accumulate(row - cols, axis=-1)

    def sweep_right_to_left(row):
        flipped = row[..., ::-1]
        return sweep_left_to_right(flipped)[..., ::-1]

    def look_at_neighbour_row(cur, prev):
        """The row above or below: straight step costs 1, diagonal steps cost sqrt(2)"""
        best = np.minimum(cur, prev + 1.0)
        best[..., 1:] = np.minimum(best[..., 1:], prev[..., :-1] + diag)
        best[..., :-1] = np.minimum(best[..., :-1], prev[..., 1:] + diag)
        return best

    # First pass: top to bottom, left to right
    for i in range(h):
        if i == 0:
            row = np.minimum(d[:, 0], 1.0)
        else:
            row = look_at_neighbour_row(d[:, i], d[:, i - 1])
        row = np.minimum(row, edge_left)
        row = sweep_left_to_right(row)
        d[:, i] = np.where(mask[:, i], row, 0.0)

    # Second pass: bottom to top, right to left
    for i in range(h - 1, -1, -1):
        if i == h - 1:
            row = np.minimum(d[:, i], 1.0)
        else:
            row = look_at_neighbour_row(d[:, i], d[:, i + 1])
        row = np.minimum(row, edge_right)
        row = sweep_right_to_left(row)
        d[:, i] = np.where(mask[:, i], row, 0.0)

    return d[0] if single else d


# ---------------------------------------------------------------- blend methods
def naive_blend(warped_images, masks):
    """Baseline (from Mustafa). Every photo is pasted over the ones before."""
    out = np.zeros_like(warped_images[0])
    for img, m in zip(warped_images, masks):
        out[m] = img[m]
    return out


def average_blend(warped_images, masks):
    """Every photo gets weight 1 in the overlaps. The hard edge goes away but
    moving things become half transparent "ghosts" and brightness steps stay."""
    imgs, m = _to_float_stack(warped_images, masks)
    out = weighted_average(imgs, m.astype(np.float64))
    return _to_uint8(out, warped_images[0])


def feather_weights(masks, power=1.0):
    """Feather weight of each photo = (distance to its own border) ** power.
    power > 1 makes the fade narrower. Returns (N, H, W), we use it for plots."""
    m = np.stack([np.asarray(mk, dtype=bool) for mk in masks])
    d = distance_transform(m)
    if power != 1.0:
        d = d ** power
    return d


def feather_blend(warped_images, masks, power=1.0):
    """Feather blending:  w_i(x) = distance from x to the border of photo i
    result = sum_i w_i * I_i / sum_i w_i
    In the overlap one photo fades out and the other fades in, so there is no hard seam.
    """
    imgs, _ = _to_float_stack(warped_images, masks)
    w = feather_weights(masks, power=power)
    out = weighted_average(imgs, w)
    return _to_uint8(out, warped_images[0])


def multiband_blend(warped_images, masks, levels=5):
    """TODO (Mohamed): multi-band blending with a Laplacian pyramid."""
    raise NotImplementedError


def gain_compensation(warped_images, masks):
    """TODO (Mohamed): fix brightness differences between the photos."""
    raise NotImplementedError
