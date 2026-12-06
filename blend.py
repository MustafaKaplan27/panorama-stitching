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
gain_compensation() can fix the brightness of the photos before blending.

We wrote all the algorithms with numpy. OpenCV is only used in the tests and experiments.
"""
import numpy as np


def blend(warped_images, masks, method="multiband", gain=False):
    """Main function, main.py calls this.
    method: "naive" | "average" | "feather" | "multiband"
    gain  : False | True | "per_channel"  (do gain compensation before blending)
    """
    if gain:
        warped_images = gain_compensation(warped_images, masks,
                                          per_channel=(gain == "per_channel"))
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


# ------------------------------------------------------------- gain compensation
def shrink_mask(mask, r=2):
    """Make a mask r pixels smaller on every side. The warping makes the outer
    pixels a bit darker, so we don't use them when we measure brightness."""
    m = np.asarray(mask, dtype=bool).copy()
    for _ in range(r):
        inner = m.copy()
        inner[1:, :] &= m[:-1, :]       # pixel above must be inside
        inner[:-1, :] &= m[1:, :]       # below
        inner[:, 1:] &= m[:, :-1]       # left
        inner[:, :-1] &= m[:, 1:]       # right
        inner[0, :] = inner[-1, :] = False      # canvas edge is outside
        inner[:, 0] = inner[:, -1] = False
        m = inner
    return m


def overlap_statistics(warped_images, masks, per_channel=False, min_overlap=100):
    """For every pair of photos (i, j):
        N_ij      = number of pixels in the overlap
        I_ij[i,j] = mean brightness of photo i in this overlap (I_ij[j,i] is for photo j)
    Brightness = mean of the 3 channels, or each channel alone if per_channel=True.
    We skip overlaps with less than min_overlap pixels."""
    imgs, m = _to_float_stack(warped_images, masks)
    if not per_channel:
        imgs = imgs.mean(axis=3, keepdims=True)     # brightness = mean of the channels
    m = np.stack([shrink_mask(mk) for mk in m])
    n, c = len(imgs), imgs.shape[3]
    N_ij = np.zeros((n, n))
    I_ij = np.zeros((n, n, c))
    for i in range(n):
        for j in range(i + 1, n):
            both = m[i] & m[j]
            count = int(both.sum())
            if count < min_overlap:
                continue
            N_ij[i, j] = N_ij[j, i] = count
            I_ij[i, j] = imgs[i][both].mean(axis=0)
            I_ij[j, i] = imgs[j][both].mean(axis=0)
    return N_ij, (I_ij if per_channel else I_ij[..., 0])


def compute_gains(warped_images, masks, sigma_n=10.0, sigma_g=0.1, per_channel=False):
    """One brightness number g_i (gain) for each photo (Brown and Lowe 2007).

    We make this as small as possible:
      E = 1/2 sum_ij N_ij [ (g_i I_ij - g_j I_ji)^2 / sigma_n^2  +  (1 - g_i)^2 / sigma_g^2 ]
      1st part: two photos should have the same brightness in their overlap
      2nd part: gains stay close to 1 (if not, all gains = 0 would also "work")
      sigma_n = noise we expect (10 grey levels), sigma_g = how much a gain can change (~10%)
    dE/dg_i = 0 gives a small linear system A g = rhs (one row for each photo).
    We solve it with np.linalg.solve.
    Returns (N,) gains, or (N, C) if per_channel=True.
    """
    N_ij, I_ij = overlap_statistics(warped_images, masks, per_channel)
    a = 1.0 / sigma_n ** 2
    b = 1.0 / sigma_g ** 2
    if I_ij.ndim == 2:
        I_ij = I_ij[..., None]
    n, c = len(N_ij), I_ij.shape[2]

    gains = np.ones((n, c))
    for ch in range(c):
        I = I_ij[..., ch]
        A = np.zeros((n, n))
        rhs = np.zeros(n)
        for i in range(n):
            for j in range(n):
                if i == j or N_ij[i, j] == 0:
                    continue
                A[i, i] += N_ij[i, j] * (2 * a * I[i, j] ** 2 + b)
                A[i, j] -= 2 * a * N_ij[i, j] * I[i, j] * I[j, i]
                rhs[i] += b * N_ij[i, j]
        # A photo without overlaps keeps gain 1
        alone = np.diag(A) == 0
        A[alone, alone] = 1.0
        rhs[alone] = 1.0
        gains[:, ch] = np.linalg.solve(A, rhs)
    return gains if per_channel else gains[:, 0]


def apply_gains(warped_images, masks, gains):
    """Multiply each photo with its gain (only where the photo is)."""
    out = []
    for img, mk, g in zip(warped_images, masks, gains):
        scaled = np.asarray(img, dtype=np.float64) * np.asarray(g)
        scaled[~np.asarray(mk, dtype=bool)] = 0
        out.append(np.clip(np.rint(scaled), 0, 255).astype(np.uint8))
    return out


def gain_compensation(warped_images, masks, per_channel=False, return_gains=False):
    """Fix brightness differences between the photos. Do it BEFORE blending.
    per_channel=True also fixes colour differences (white balance).
    Returns the fixed images (and the gains if return_gains=True)."""
    gains = compute_gains(warped_images, masks, per_channel=per_channel)
    out = apply_gains(warped_images, masks, gains)
    return (out, gains) if return_gains else out
