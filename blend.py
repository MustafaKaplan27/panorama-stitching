import numpy as np


def blend(warped_images, masks, method="multiband", gain=False):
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


def _as_float_image(img):
    img = np.asarray(img, dtype=np.float32)
    return img[..., None] if img.ndim == 2 else img


def _check_inputs(warped_images, masks):
    if len(warped_images) != len(masks) or len(masks) == 0:
        raise ValueError("Need the same number (at least 1) of images and masks")
    shape = np.asarray(masks[0]).shape
    for im, mk in zip(warped_images, masks):
        if np.asarray(im).shape[:2] != shape or np.asarray(mk).shape != shape:
            raise ValueError("All images and masks must have the same (H, W) size "
                             "(the canvas size)")


def _to_uint8(img, like):
    out = np.clip(np.rint(img), 0, 255).astype(np.uint8)
    if np.asarray(like).ndim == 2:
        out = out[..., 0]
    return out


def weighted_average(warped_images, weight_maps):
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


def distance_transform(mask, edge_is_border=True):
    mask = np.asarray(mask, dtype=bool)
    single = mask.ndim == 2
    if single:
        mask = mask[None]
    n, h, w = mask.shape
    diag = np.sqrt(2.0)
    big = float(h + w)

    d = np.where(mask, big, 0.0)
    cols = np.arange(w, dtype=np.float64)
    if edge_is_border:
        edge_left = cols + 1.0
        edge_right = w - cols
        edge_row = 1.0
    else:
        edge_left = edge_right = np.full(w, big)
        edge_row = big

    def sweep_left_to_right(row):
        return cols + np.minimum.accumulate(row - cols, axis=-1)

    def sweep_right_to_left(row):
        return sweep_left_to_right(row[..., ::-1])[..., ::-1]

    def look_at_neighbour_row(cur, prev):
        best = np.minimum(cur, prev + 1.0)
        best[..., 1:] = np.minimum(best[..., 1:], prev[..., :-1] + diag)
        best[..., :-1] = np.minimum(best[..., :-1], prev[..., 1:] + diag)
        return best

    for i in range(h):
        if i == 0:
            row = np.minimum(d[:, 0], edge_row)
        else:
            row = look_at_neighbour_row(d[:, i], d[:, i - 1])
        row = np.minimum(row, edge_left)
        row = sweep_left_to_right(row)
        d[:, i] = np.where(mask[:, i], row, 0.0)

    for i in range(h - 1, -1, -1):
        if i == h - 1:
            row = np.minimum(d[:, i], edge_row)
        else:
            row = look_at_neighbour_row(d[:, i], d[:, i + 1])
        row = np.minimum(row, edge_right)
        row = sweep_right_to_left(row)
        d[:, i] = np.where(mask[:, i], row, 0.0)

    return d[0] if single else d


def naive_blend(warped_images, masks):
    out = np.zeros_like(warped_images[0])
    for img, m in zip(warped_images, masks):
        out[m] = img[m]
    return out


def average_blend(warped_images, masks):
    _check_inputs(warped_images, masks)
    weights = (np.asarray(mk, dtype=np.float32) for mk in masks)
    out = weighted_average(warped_images, weights)
    return _to_uint8(out, warped_images[0])


def feather_weights(masks, power=1.0):
    m = np.stack([np.asarray(mk, dtype=bool) for mk in masks])
    d = distance_transform(m)
    if power != 1.0:
        d = d ** power
    return d


def feather_blend(warped_images, masks, power=1.0):
    _check_inputs(warped_images, masks)
    weights = (distance_transform(mk) ** power for mk in masks)
    out = weighted_average(warped_images, weights)
    return _to_uint8(out, warped_images[0])


_KERNEL = np.array([1, 4, 6, 4, 1], dtype=np.float32) / 16.0


def gaussian_blur(img):
    img = np.asarray(img, dtype=np.float32)
    h, w = img.shape[:2]
    pad = [(2, 2), (2, 2)] + [(0, 0)] * (img.ndim - 2)
    p = np.pad(img, pad, mode="reflect")
    vert = sum(k * p[i:i + h] for i, k in enumerate(_KERNEL))
    return sum(k * vert[:, i:i + w] for i, k in enumerate(_KERNEL))


def downsample(img):
    return gaussian_blur(img)[::2, ::2]


def upsample(img, shape):
    h, w = shape[:2]
    up = np.zeros((h, w) + img.shape[2:], dtype=np.float32)
    up[::2, ::2] = img
    return 4.0 * gaussian_blur(up)


def gaussian_pyramid(img, levels):
    pyr = [np.asarray(img, dtype=np.float32)]
    for _ in range(levels):
        pyr.append(downsample(pyr[-1]))
    return pyr


def laplacian_pyramid(img, levels):
    g = gaussian_pyramid(img, levels)
    lap = [g[k] - upsample(g[k + 1], g[k].shape) for k in range(levels)]
    lap.append(g[-1])
    return lap


def collapse_pyramid(lap):
    img = lap[-1]
    for band in reversed(lap[:-1]):
        img = upsample(img, band.shape) + band
    return img


def max_levels(shape, smallest=8):
    levels, h, w = 0, shape[0], shape[1]
    while min(h, w) // 2 >= smallest:
        h, w = (h + 1) // 2, (w + 1) // 2
        levels += 1
    return levels


def fill_outside(img, mask):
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
        alpha = np.clip(weights[k], 0.0, 1.0)[..., None]
        filled = alpha * average(colours[k], weights[k]) + (1 - alpha) * from_below
    return filled


def seam_masks(masks):
    best = np.zeros(np.asarray(masks[0]).shape, dtype=np.float64)
    owner = np.full(best.shape, -1, dtype=np.int32)
    for i, mk in enumerate(masks):
        d = distance_transform(mk, edge_is_border=False)
        better = d > best
        best[better] = d[better]
        owner[better] = i
    return [owner == i for i in range(len(masks))]


def multiband_blend(warped_images, masks, levels=5):
    _check_inputs(warped_images, masks)
    first = np.asarray(warped_images[0])
    H, W = first.shape[:2]
    levels = min(levels, max_levels((H, W)))
    step = 2 ** levels
    union = np.any(np.stack([np.asarray(m, dtype=bool) for m in masks]), axis=0)

    sizes = [(-(-H // 2 ** k), -(-W // 2 ** k)) for k in range(levels + 1)]
    channels = 1 if first.ndim == 2 else first.shape[2]
    sum_bands = [np.zeros(sz + (channels,), np.float32) for sz in sizes]
    sum_weights = [np.zeros(sz, np.float32) for sz in sizes]

    for img, mk, seam in zip(warped_images, masks, seam_masks(masks)):
        if not seam.any():
            continue

        y0, y1, x0, x1 = _box_around(np.asarray(mk, dtype=bool), margin=4 * step,
                                     align=step)
        crop = _as_float_image(np.asarray(img)[y0:y1, x0:x1])
        bands = laplacian_pyramid(fill_outside(crop, np.asarray(mk)[y0:y1, x0:x1]), levels)
        weights = gaussian_pyramid(seam[y0:y1, x0:x1].astype(np.float32), levels)
        for k in range(levels + 1):
            r, c = y0 // 2 ** k, x0 // 2 ** k
            h, w = weights[k].shape
            sum_bands[k][r:r + h, c:c + w] += weights[k][..., None] * bands[k]
            sum_weights[k][r:r + h, c:c + w] += weights[k]

    blended = [b / np.maximum(w, 1e-6)[..., None] for b, w in zip(sum_bands, sum_weights)]
    out = collapse_pyramid(blended)
    out[~union] = 0
    return _to_uint8(out, warped_images[0])


def _box_around(mask, margin, align):
    H, W = mask.shape
    rows = np.nonzero(mask.any(axis=1))[0]
    cols = np.nonzero(mask.any(axis=0))[0]
    y0 = max(0, rows[0] - margin) // align * align
    x0 = max(0, cols[0] - margin) // align * align
    y1 = min(H, rows[-1] + 1 + margin)
    x1 = min(W, cols[-1] + 1 + margin)
    return y0, y1, x0, x1


def shrink_mask(mask, r=2):
    m = np.asarray(mask, dtype=bool).copy()
    for _ in range(r):
        inner = m.copy()
        inner[1:, :] &= m[:-1, :]
        inner[:-1, :] &= m[1:, :]
        inner[:, 1:] &= m[:, :-1]
        inner[:, :-1] &= m[:, 1:]
        inner[0, :] = inner[-1, :] = False
        inner[:, 0] = inner[:, -1] = False
        m = inner
    return m


def overlap_statistics(warped_images, masks, per_channel=False, min_overlap=100):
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
        I_ij = I_ij.mean(axis=2)
    return N_ij, I_ij


def compute_gains(warped_images, masks, sigma_n=10.0, sigma_g=0.1, per_channel=False):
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

        alone = np.diag(A) == 0
        A[alone, alone] = 1.0
        rhs[alone] = 1.0
        gains[:, ch] = np.linalg.solve(A, rhs)
    return gains if per_channel else gains[:, 0]


def apply_gains(warped_images, masks, gains):
    out = []
    for img, mk, g in zip(warped_images, masks, gains):
        scaled = np.asarray(img, dtype=np.float64) * np.asarray(g)
        scaled[~np.asarray(mk, dtype=bool)] = 0
        out.append(np.clip(np.rint(scaled), 0, 255).astype(np.uint8))
    return out


def gain_compensation(warped_images, masks, per_channel=False, return_gains=False):
    gains = compute_gains(warped_images, masks, per_channel=per_channel)
    out = apply_gains(warped_images, masks, gains)
    return (out, gains) if return_gains else out
