"""Blending (Mohamed)

Input comes from warp_to_canvas (Zahra):
    warped_images : N images (H, W, 3) uint8, all have the canvas size, black where the photo is not
    masks         : N bool arrays (H, W), True where the photo is on the canvas
Output is one panorama (H, W, 3) uint8

Methods from simple to best:
    naive     - every photo is pasted on top of the others (hard seams)
    average   - normal average in the overlaps
    feather   - weighted average, the weight goes down to 0 at the border of each photo
    multiband - Laplacian pyramid blending (sharp details and smooth colours)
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


# --------------------------------------------------------------------- helpers
def _as_float_image(img):
    """Image as float32 (H, W, C). A gray image gets a channel axis."""
    img = np.asarray(img, dtype=np.float32)
    return img[..., None] if img.ndim == 2 else img


def _check_inputs(warped_images, masks):
    """Stop with a clear message if the images and masks don't fit together."""
    if len(warped_images) != len(masks) or len(masks) == 0:
        raise ValueError("Need the same number (at least 1) of images and masks")
    shape = np.asarray(masks[0]).shape
    for im, mk in zip(warped_images, masks):
        if np.asarray(im).shape[:2] != shape or np.asarray(mk).shape != shape:
            raise ValueError("All images and masks must have the same (H, W) size "
                             "(the canvas size)")


def _to_uint8(img, like):
    """Round, keep values in 0..255, and remove the channel axis again for gray images."""
    out = np.clip(np.rint(img), 0, 255).astype(np.uint8)
    if np.asarray(like).ndim == 2:
        out = out[..., 0]
    return out


def weighted_average(warped_images, weight_maps):
    """result(x) = sum_i w_i(x) * I_i(x) / sum_i w_i(x)

    We add the photos one by one so we don't need much memory
    (weight_maps can be a generator). Pixels with weight 0 stay black.
    Returns float32 (H, W, C).
    """
    total_colour, total_weight = None, None
    for img, w in zip(warped_images, weight_maps):
        img = _as_float_image(img)
        w = np.asarray(w, dtype=np.float32)
        if total_colour is None:
            total_colour = np.zeros_like(img)
            total_weight = np.zeros(w.shape, dtype=np.float32)
        total_colour += w[..., None] * img
        total_weight += w
    covered = total_weight > 0
    total_colour[covered] /= total_weight[covered][:, None]
    return total_colour


# ------------------------------------------------------------ distance transform
def distance_transform(mask, edge_is_border=True):
    """Distance from each True pixel to the closest False pixel (0 outside the photo).

    Two pass "chamfer" method with 8 neighbours. A straight step is 1 and a
    diagonal step is sqrt(2). First pass goes top to bottom, second pass bottom
    to top. The result is max ~8% bigger than the exact distance.
    Speed trick: in one row  d[j] = min(d[j], d[j-1] + 1)  is the same as
    j + running_min(d - j), and numpy does this in one call (np.minimum.accumulate).

    edge_is_border: True  = the canvas edge is also a border (for feathering)
                    False = only real False pixels are a border (for seam_masks)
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
    if edge_is_border:                      # distance to the canvas edge
        edge_left = cols + 1.0
        edge_right = w - cols
        edge_row = 1.0
    else:                                   # the canvas edge is not a border
        edge_left = edge_right = np.full(w, big)
        edge_row = big

    def sweep_left_to_right(row):
        # row[j] = min over k <= j of row[k] + (j - k)
        return cols + np.minimum.accumulate(row - cols, axis=-1)

    def sweep_right_to_left(row):
        return sweep_left_to_right(row[..., ::-1])[..., ::-1]

    def look_at_neighbour_row(cur, prev):
        # The row above or below: straight step costs 1, diagonal steps cost sqrt(2)
        best = np.minimum(cur, prev + 1.0)
        best[..., 1:] = np.minimum(best[..., 1:], prev[..., :-1] + diag)
        best[..., :-1] = np.minimum(best[..., :-1], prev[..., 1:] + diag)
        return best

    # First pass: top to bottom, left to right
    for i in range(h):
        if i == 0:
            row = np.minimum(d[:, 0], edge_row)
        else:
            row = look_at_neighbour_row(d[:, i], d[:, i - 1])
        row = np.minimum(row, edge_left)
        row = sweep_left_to_right(row)
        d[:, i] = np.where(mask[:, i], row, 0.0)

    # Second pass: bottom to top, right to left
    for i in range(h - 1, -1, -1):
        if i == h - 1:
            row = np.minimum(d[:, i], edge_row)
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
    _check_inputs(warped_images, masks)
    weights = (np.asarray(mk, dtype=np.float32) for mk in masks)
    out = weighted_average(warped_images, weights)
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
    _check_inputs(warped_images, masks)
    weights = (distance_transform(mk) ** power for mk in masks)   # one by one
    out = weighted_average(warped_images, weights)
    return _to_uint8(out, warped_images[0])


# --------------------------------------------------------------- image pyramids
# 5 tap filter from Burt and Adelson (1983). It is a simple Gaussian blur.
# The numbers add up to 1 so the brightness stays the same.
_KERNEL = np.array([1, 4, 6, 4, 1], dtype=np.float32) / 16.0


def gaussian_blur(img):
    """5x5 blur, done as two 1D blurs (first columns then rows). At the border the image is mirrored."""
    img = np.asarray(img, dtype=np.float32)
    h, w = img.shape[:2]
    pad = [(2, 2), (2, 2)] + [(0, 0)] * (img.ndim - 2)
    p = np.pad(img, pad, mode="reflect")
    vert = sum(k * p[i:i + h] for i, k in enumerate(_KERNEL))      # columns
    return sum(k * vert[:, i:i + w] for i, k in enumerate(_KERNEL))  # rows


def downsample(img):
    """Half size: blur and then keep every 2nd pixel."""
    return gaussian_blur(img)[::2, ::2]


def upsample(img, shape):
    """Double size to `shape`. Put the pixels on every 2nd row and column, blur
    to fill the gaps, and multiply by 4 because 3 of 4 pixels were zero."""
    h, w = shape[:2]
    up = np.zeros((h, w) + img.shape[2:], dtype=np.float32)
    up[::2, ::2] = img
    return 4.0 * gaussian_blur(up)


def gaussian_pyramid(img, levels):
    """Full size, 1/2, 1/4 ... every level more blurry (levels + 1 images)."""
    pyr = [np.asarray(img, dtype=np.float32)]
    for _ in range(levels):
        pyr.append(downsample(pyr[-1]))
    return pyr


def laplacian_pyramid(img, levels):
    """Split an image into bands, from fine details to big smooth colours:
        L_k = G_k - upsample(G_{k+1}),   L_top = G_top
    collapse_pyramid() adds them back and gives the same image again."""
    g = gaussian_pyramid(img, levels)
    lap = [g[k] - upsample(g[k + 1], g[k].shape) for k in range(levels)]
    lap.append(g[-1])
    return lap


def collapse_pyramid(lap):
    """Build the image again. Start with the smallest band, upsample it and add the next one."""
    img = lap[-1]
    for band in reversed(lap[:-1]):
        img = upsample(img, band.shape) + band
    return img


def max_levels(shape, smallest=8):
    """How many times we can make the image half size before one side gets smaller than `smallest`."""
    levels, h, w = 0, shape[0], shape[1]
    while min(h, w) // 2 >= smallest:
        h, w = (h + 1) // 2, (w + 1) // 2
        levels += 1
    return levels


def fill_outside(img, mask):
    """Fill the black area outside a photo with its own blurry colours ("push pull").
    Without this the blurry bands take in the black and we get dark halos.
    push: make the photo smaller again and again, average only the real photo pixels
    pull: go back up, keep the real pixels and fill the holes from the level below
    Pixels inside the mask don't change."""
    img = np.asarray(img, dtype=np.float32)
    w = np.asarray(mask, dtype=np.float32)
    colours, weights = [img * w[..., None]], [w]
    while min(colours[-1].shape[:2]) > 4:
        colours.append(downsample(colours[-1]))
        weights.append(downsample(weights[-1]))

    def average(c, wt):
        return c / np.maximum(wt, 1e-6)[..., None]

    filled = average(colours[-1], weights[-1])
    for k in range(len(colours) - 2, -1, -1):
        from_below = upsample(filled, colours[k].shape)
        alpha = np.clip(weights[k], 0.0, 1.0)[..., None]   # how much real photo is here
        filled = alpha * average(colours[k], weights[k]) + (1 - alpha) * from_below
    return filled


def seam_masks(masks):
    """Give each pixel to ONE photo, the one where the pixel is most far from the border.
    This puts the seam in the middle of the overlap.
    Here the canvas edge is not a border. If it was, the first photo wins a thin
    strip in the top and bottom rows until its own border, and that gave wrong colours."""
    best = np.zeros(np.asarray(masks[0]).shape, dtype=np.float64)
    owner = np.full(best.shape, -1, dtype=np.int32)
    for i, mk in enumerate(masks):
        d = distance_transform(mk, edge_is_border=False)
        better = d > best
        best[better] = d[better]
        owner[better] = i
    return [owner == i for i in range(len(masks))]


def multiband_blend(warped_images, masks, levels=5):
    """Multi-band blending (Burt and Adelson 1983, also used by Brown and Lowe 2007).

    Feather has only one fade width. Wide fade = ghosting, narrow fade = you see a colour step.
    Multi-band uses a different fade width for each band:
      1. seam_masks: each pixel belongs to one photo
      2. Laplacian pyramid of each photo (fine details ... big smooth colours)
      3. Gaussian pyramid of each seam mask (sharp ... very blurry)
      4. blend each band:  band_k = sum_i G_k(mask_i) * L_k(photo_i) / sum_i G_k(mask_i)
         fine details  -> sharp mask  -> no ghosting
         smooth colour -> blurry mask -> no colour step
      5. collapse the pyramid
    levels: more levels = wider fade for the smooth colours (less for small images).
    """
    _check_inputs(warped_images, masks)
    first = np.asarray(warped_images[0])
    H, W = first.shape[:2]
    levels = min(levels, max_levels((H, W)))
    step = 2 ** levels
    union = np.any(np.stack([np.asarray(m, dtype=bool) for m in masks]), axis=0)

    # Sums for the whole canvas, one for each band (band k is 2^k times smaller)
    sizes = [(-(-H // 2 ** k), -(-W // 2 ** k)) for k in range(levels + 1)]
    channels = 1 if first.ndim == 2 else first.shape[2]
    sum_bands = [np.zeros(sz + (channels,), np.float32) for sz in sizes]
    sum_weights = [np.zeros(sz, np.float32) for sz in sizes]

    for img, mk, seam in zip(warped_images, masks, seam_masks(masks)):
        if not seam.any():
            continue                                    # this photo is fully hidden
        # Faster: only work on a box around this photo. The box has a margin for the
        # blurry masks and starts at a multiple of 2^levels so all bands fit on the canvas
        y0, y1, x0, x1 = _box_around(np.asarray(mk, dtype=bool), margin=4 * step,
                                     align=step)
        crop = _as_float_image(np.asarray(img)[y0:y1, x0:x1])
        bands = laplacian_pyramid(fill_outside(crop, np.asarray(mk)[y0:y1, x0:x1]), levels)
        weights = gaussian_pyramid(seam[y0:y1, x0:x1].astype(np.float32), levels)
        for k in range(levels + 1):
            r, c = y0 // 2 ** k, x0 // 2 ** k            # where the box is in band k
            h, w = weights[k].shape
            sum_bands[k][r:r + h, c:c + w] += weights[k][..., None] * bands[k]
            sum_weights[k][r:r + h, c:c + w] += weights[k]

    blended = [b / np.maximum(w, 1e-6)[..., None] for b, w in zip(sum_bands, sum_weights)]
    out = collapse_pyramid(blended)
    out[~union] = 0                                     # empty canvas stays black
    return _to_uint8(out, warped_images[0])


def _box_around(mask, margin, align):
    """Box (y0, y1, x0, x1) around the mask plus `margin`. y0 and x0 are rounded
    down to a multiple of `align`. The box stays inside the canvas."""
    H, W = mask.shape
    rows = np.nonzero(mask.any(axis=1))[0]
    cols = np.nonzero(mask.any(axis=0))[0]
    y0 = max(0, rows[0] - margin) // align * align
    x0 = max(0, cols[0] - margin) // align * align
    y1 = min(H, rows[-1] + 1 + margin)
    x1 = min(W, cols[-1] + 1 + margin)
    return y0, y1, x0, x1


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
    _check_inputs(warped_images, masks)
    imgs = [np.asarray(im) for im in warped_images]
    imgs = [im[..., None] if im.ndim == 2 else im for im in imgs]
    m = [shrink_mask(mk) for mk in masks]
    n, c = len(imgs), imgs[0].shape[2]
    N_ij = np.zeros((n, n))
    I_ij = np.zeros((n, n, c))
    for i in range(n):
        for j in range(i + 1, n):
            both = m[i] & m[j]
            count = int(both.sum())
            if count < min_overlap:
                continue
            N_ij[i, j] = N_ij[j, i] = count
            I_ij[i, j] = imgs[i][both].mean(axis=0, dtype=np.float64)
            I_ij[j, i] = imgs[j][both].mean(axis=0, dtype=np.float64)
    if not per_channel:
        I_ij = I_ij.mean(axis=2)        # brightness = mean of the channels
    return N_ij, I_ij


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
