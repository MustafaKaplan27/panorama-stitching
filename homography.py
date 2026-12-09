
import cv2
import numpy as np

from features import detect_and_describe, match_features, matched_points


# ---------------------------------------------------------------- yardımcılar
def to_homogeneous(pts):
    return np.concatenate([pts, np.ones(pts.shape[:-1] + (1,))], axis=-1)


def apply_homography(H, pts):

    p = to_homogeneous(pts) @ np.swapaxes(H, -1, -2)
    w = p[..., 2:3]
    w = np.where(np.abs(w) < 1e-12, 1e-12, w)
    return p[..., :2] / w


def normalize_points(pts):

    centroid = pts.mean(axis=-2, keepdims=True)                     # (...,1,2)
    mean_dist = np.linalg.norm(pts - centroid, axis=-1).mean(axis=-1)
    s = np.sqrt(2) / np.maximum(mean_dist, 1e-12)                   # (...)
    T = np.zeros(s.shape + (3, 3))
    T[..., 0, 0] = s
    T[..., 1, 1] = s
    T[..., 0, 2] = -s * centroid[..., 0, 0]
    T[..., 1, 2] = -s * centroid[..., 0, 1]
    T[..., 2, 2] = 1
    return (pts - centroid) * s[..., None, None], T


def transfer_error(H, src, dst):
    return np.linalg.norm(apply_homography(H, src) - dst, axis=-1)


def symmetric_transfer_error(H, src, dst):

    singular = np.abs(np.linalg.det(H)) < 1e-12
    H_safe = np.where(singular[..., None, None], np.eye(3), H)
    Hinv = np.linalg.inv(H_safe)
    err = transfer_error(H_safe, src, dst) + transfer_error(Hinv, dst, src)
    return np.where(singular[..., None], np.inf, err)


def is_degenerate(pts, tol=1e-6):

    deg = np.zeros(pts.shape[:-2], bool)
    for i, j, k in [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)]:
        a, b, c = pts[..., i, :], pts[..., j, :], pts[..., k, :]
        area = np.abs((b[..., 0] - a[..., 0]) * (c[..., 1] - a[..., 1]) -
                      (b[..., 1] - a[..., 1]) * (c[..., 0] - a[..., 0]))
        deg |= area < tol
    return deg


def ransac_iterations(w, confidence=0.995, s=4):

    if w >= 1:
        return 1
    if w <= 0:
        return np.inf
    return int(np.ceil(np.log(1 - confidence) / np.log(max(1 - w ** s, 1e-12))))


# ---------------------------------------------------------------------- DLT
def dlt_homography(src, dst):

    assert src.shape[-2] >= 4 and src.shape == dst.shape
    src_n, T1 = normalize_points(src)
    dst_n, T2 = normalize_points(dst)

    x, y = src_n[..., 0], src_n[..., 1]
    u, v = dst_n[..., 0], dst_n[..., 1]
    zeros, ones = np.zeros_like(x), np.ones_like(x)
    n_rows = 2 * src.shape[-2]
    # 4 noktada A 8x9 olur; 9. tekil vektörü de alabilmek için sona bir
    # sıfır satır eklenir (çözümü değiştirmez).
    A = np.zeros(src.shape[:-2] + (max(n_rows, 9), 9))
    A[..., 0:n_rows:2, :] = np.stack([-x, -y, -ones, zeros, zeros, zeros, u * x, u * y, u], axis=-1)
    A[..., 1:n_rows:2, :] = np.stack([zeros, zeros, zeros, -x, -y, -ones, v * x, v * y, v], axis=-1)

    # full_matrices=False: çok noktada dev U matrisini (2N x 2N) hesaplamaz
    _, _, Vt = np.linalg.svd(A, full_matrices=False)
    Hn = Vt[..., -1, :].reshape(src.shape[:-2] + (3, 3))
    H = np.linalg.inv(T2) @ Hn @ T1          # normalizasyonu geri al

    # H[2,2] = 1 olacak şekilde ölçekle (sıfıra çok yakınsa dokunma)
    h33 = H[..., 2:3, 2:3]
    return np.where(np.abs(h33) > 1e-12, H / np.where(h33 == 0, 1, h33), H)


# ------------------------------------------------------------------- RANSAC
def score_models(err, thresh):
    mask = err < thresh
    count = mask.sum(axis=-1)
    mean_err = np.where(mask, err, 0).sum(axis=-1) / np.maximum(count, 1)
    mean_err = np.where(count > 0, mean_err, np.inf)
    return mask, count, mean_err


def is_better(count, mean_err, best_count, best_err):
    return count > best_count or (count == best_count and mean_err < best_err)


def local_optimization(src, dst, mask, thresh, rng, inner_iters=10,
                       ls_steps=4, thresh_mult=3.0, max_sample=12):

    inl = np.flatnonzero(mask)
    if len(inl) < 8:
        return None, None, 0, np.inf
    best = (None, None, 0, np.inf)
    sample_size = min(max_sample, len(inl) // 2)
    for k in range(inner_iters + 1):
        sample = inl if k == 0 else rng.choice(inl, sample_size, replace=False)
        H = dlt_homography(src[sample], dst[sample])
        for t in np.linspace(thresh_mult * thresh, thresh, ls_steps):
            m = symmetric_transfer_error(H, src, dst) < t
            if m.sum() < 4:
                break
            H = dlt_homography(src[m], dst[m])
        m, count, mean_err = score_models(symmetric_transfer_error(H, src, dst), thresh)
        if is_better(count, mean_err, best[2], best[3]):
            best = (H, m, int(count), float(mean_err))
    return best


def ransac_homography(src, dst, thresh=4.0, confidence=0.995,
                      max_iters=5000, seed=None, local_opt=False, batch_size=200):

    n = len(src)
    if n < 4:
        return None, np.zeros(n, bool), {"iters": 0}
    rng = np.random.default_rng(seed)

    best_mask, best_count, best_err = None, 0, np.inf
    needed, it, lo_runs = max_iters, 0, 0
    while it < min(needed, max_iters):
        k = min(batch_size, min(needed, max_iters) - it)
        it += k
        idx = rng.integers(0, n, size=(k, 4))
        S, D = src[idx], dst[idx]                                   # (k,4,2)
        ok = ~(is_degenerate(S) | is_degenerate(D))
        if not ok.any():
            continue
        Hs = dlt_homography(S[ok], D[ok])                           # (k',3,3)
        masks, counts, mean_errs = score_models(
            symmetric_transfer_error(Hs, src, dst), thresh)         # (k',n)
        j = np.lexsort((mean_errs, -counts))[0]
        if not is_better(counts[j], mean_errs[j], best_count, best_err):
            continue
        best_mask, best_count, best_err = masks[j], int(counts[j]), float(mean_errs[j])

        if local_opt:
            lo_runs += 1
            _, m, c, e = local_optimization(src, dst, best_mask, thresh, rng)
            if is_better(c, e, best_count, best_err):
                best_mask, best_count, best_err = m, c, e

        needed = ransac_iterations(best_count / n, confidence)

    if best_count < 4:
        return None, np.zeros(n, bool), {"iters": it, "lo_runs": lo_runs}

    H = dlt_homography(src[best_mask], dst[best_mask])
    mask = symmetric_transfer_error(H, src, dst) < thresh
    if mask.sum() >= 4:
        H = dlt_homography(src[mask], dst[mask])
    else:
        mask = best_mask
    return H, mask, {"iters": it, "inliers": int(mask.sum()), "total": n,
                     "lo_runs": lo_runs}


# -------------------------------------------- tek giriş noktası (ekip arayüzü)
def find_homography(src, dst, backend="ours", thresh=4.0, seed=None):
    """Nokta eşleşmelerinden H.

    backend: "ours" | "ours_lo" (LO-RANSAC) | "cv2_ransac" | "magsac".
    """
    if backend in ("ours", "ours_lo"):
        H, mask, _ = ransac_homography(src, dst, thresh=thresh, seed=seed,
                                       local_opt=(backend == "ours_lo"))
        return H, mask
    flag = {"cv2_ransac": cv2.RANSAC, "magsac": cv2.USAC_MAGSAC}[backend]
    H, mask = cv2.findHomography(src.astype(np.float32), dst.astype(np.float32),
                                 flag, thresh)
    mask = mask.ravel().astype(bool) if mask is not None else np.zeros(len(src), bool)
    return H, mask


def estimate_homography(img_src, img_dst, backend="ours", method="sift",
                        ratio=0.75, thresh=4.0, min_inliers=15):

    k1, d1 = detect_and_describe(img_src, method)
    k2, d2 = detect_and_describe(img_dst, method)
    matches = match_features(d1, d2, method, ratio)
    info = {"n_matches": len(matches), "kps": (k1, k2), "matches": matches}
    if len(matches) < 4:
        return None, np.zeros(0, bool), info
    src, dst = matched_points(k1, k2, matches)
    H, mask = find_homography(src, dst, backend, thresh)
    info.update(n_inliers=int(mask.sum()), src=src, dst=dst)
    if H is None or mask.sum() < min_inliers:
        return None, mask, info
    return H, mask, info


def draw_inlier_matches(img_src, img_dst, info, mask, max_draw=150):
    k1, k2 = info["kps"]
    matches = info["matches"]
    idx = np.arange(len(matches))
    np.random.default_rng(0).shuffle(idx)
    idx = idx[:max_draw]
    inl = [matches[i] for i in idx if mask[i]]
    out = [matches[i] for i in idx if not mask[i]]
    vis = cv2.drawMatches(img_src, k1, img_dst, k2, out, None,
                          matchColor=(0, 0, 255), singlePointColor=None,
                          flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    vis = cv2.drawMatches(img_src, k1, img_dst, k2, inl, vis,
                          matchColor=(0, 200, 0), singlePointColor=None,
                          flags=cv2.DrawMatchesFlags_DRAW_OVER_OUTIMG |
                          cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    return vis
