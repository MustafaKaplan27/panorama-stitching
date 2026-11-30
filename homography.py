"""Homografi kestirimi: normalize DLT + kendi RANSAC'ımız (Kişi 1 - Geometri).

Konvansiyon (TÜM EKİP İÇİN): H, kaynak (src) noktaları hedef (dst) noktalara taşır:
    dst ~ H @ src   (homojen koordinatlarda)
"""
import cv2
import numpy as np

from features import detect_and_describe, match_features, matched_points


# ---------------------------------------------------------------- yardımcılar
def to_homogeneous(pts):
    return np.hstack([pts, np.ones((len(pts), 1))])


def apply_homography(H, pts):
    """(N,2) noktalara H uygular, (N,2) döndürür."""
    p = to_homogeneous(pts) @ H.T
    w = p[:, 2:3]
    w = np.where(np.abs(w) < 1e-12, 1e-12, w)
    return p[:, :2] / w


def normalize_points(pts):
    """Hartley normalizasyonu: merkez orijine, ortalama uzaklık sqrt(2).

    Dönüş: (normalize noktalar, 3x3 dönüşüm T) öyle ki p_norm = T @ p.
    """
    centroid = pts.mean(axis=0)
    mean_dist = np.mean(np.linalg.norm(pts - centroid, axis=1))
    s = np.sqrt(2) / max(mean_dist, 1e-12)
    T = np.array([[s, 0, -s * centroid[0]],
                  [0, s, -s * centroid[1]],
                  [0, 0, 1]])
    return apply_homography(T, pts), T


def transfer_error(H, src, dst):
    """İleri yönlü yeniden izdüşüm hatası ||dst - H(src)|| (piksel)."""
    return np.linalg.norm(apply_homography(H, src) - dst, axis=1)


def symmetric_transfer_error(H, src, dst):
    """Simetrik hata: ileri + geri yön. RANSAC'ta daha kararlı."""
    try:
        Hinv = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        return np.full(len(src), np.inf)
    return transfer_error(H, src, dst) + transfer_error(Hinv, dst, src)


def is_degenerate(pts, tol=1e-6):
    """4 noktadan herhangi 3'ü doğrusal mı? (Homografi tanımsız olur.)"""
    for i in range(4):
        a, b, c = np.delete(pts, i, axis=0)
        area = abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
        if area < tol:
            return True
    return False


# ---------------------------------------------------------------------- DLT
def dlt_homography(src, dst):
    """Normalize DLT. En az 4 eşleşme; fazlası varsa en küçük kareler (SVD).

    Her eşleşme için A matrisine iki satır:
        [-x, -y, -1,  0,  0,  0, u*x, u*y, u]
        [ 0,  0,  0, -x, -y, -1, v*x, v*y, v]
    h = A'nın en küçük tekil değerine karşılık gelen sağ tekil vektör.
    """
    assert len(src) >= 4 and len(src) == len(dst)
    src_n, T1 = normalize_points(src)
    dst_n, T2 = normalize_points(dst)

    x, y = src_n[:, 0], src_n[:, 1]
    u, v = dst_n[:, 0], dst_n[:, 1]
    zeros, ones = np.zeros_like(x), np.ones_like(x)
    A = np.empty((2 * len(src), 9))
    A[0::2] = np.stack([-x, -y, -ones, zeros, zeros, zeros, u * x, u * y, u], axis=1)
    A[1::2] = np.stack([zeros, zeros, zeros, -x, -y, -ones, v * x, v * y, v], axis=1)

    _, _, Vt = np.linalg.svd(A)
    Hn = Vt[-1].reshape(3, 3)
    H = np.linalg.inv(T2) @ Hn @ T1          # normalizasyonu geri al
    return H / H[2, 2] if abs(H[2, 2]) > 1e-12 else H


# ------------------------------------------------------------------- RANSAC
def ransac_homography(src, dst, thresh=4.0, confidence=0.995,
                      max_iters=5000, seed=None):
    """Kendi RANSAC'ımız.

    - Her iterasyonda rastgele 4 eşleşme, DLT ile H.
    - Simetrik transfer hatası < thresh olanlar inlier.
    - İterasyon sayısı uyarlamalı: N = log(1-p) / log(1 - w^4)
    - Sonunda en iyi modelin tüm inlier'larıyla H yeniden kestirilir.

    Dönüş: (H, inlier_mask, info)
    """
    n = len(src)
    if n < 4:
        return None, np.zeros(n, bool), {"iters": 0}
    rng = np.random.default_rng(seed)

    best_mask, best_count, best_err = None, 0, np.inf
    needed, it = max_iters, 0
    while it < min(needed, max_iters):
        it += 1
        idx = rng.choice(n, 4, replace=False)
        if is_degenerate(src[idx]) or is_degenerate(dst[idx]):
            continue
        H = dlt_homography(src[idx], dst[idx])
        err = symmetric_transfer_error(H, src, dst)
        mask = err < thresh
        count = int(mask.sum())
        # eşitlikte daha düşük ortalama hataya sahip modeli seç
        mean_err = err[mask].mean() if count else np.inf
        if count > best_count or (count == best_count and mean_err < best_err):
            best_mask, best_count, best_err = mask, count, mean_err
            w = count / n
            if 0 < w < 1:
                needed = int(np.ceil(np.log(1 - confidence) /
                                     np.log(max(1 - w ** 4, 1e-12))))
            elif w == 1:
                needed = it

    if best_count < 4:
        return None, np.zeros(n, bool), {"iters": it}

    # Tüm inlier'larla yeniden kestir, inlier kümesini bir kez güncelle
    H = dlt_homography(src[best_mask], dst[best_mask])
    mask = symmetric_transfer_error(H, src, dst) < thresh
    if mask.sum() >= 4:
        H = dlt_homography(src[mask], dst[mask])
    else:
        mask = best_mask
    return H, mask, {"iters": it, "inliers": int(mask.sum()), "total": n}


# -------------------------------------------- tek giriş noktası (ekip arayüzü)
def find_homography(src, dst, backend="ours", thresh=4.0, seed=None):
    """Nokta eşleşmelerinden H. backend: "ours" | "cv2_ransac" | "magsac"."""
    if backend == "ours":
        H, mask, _ = ransac_homography(src, dst, thresh=thresh, seed=seed)
        return H, mask
    flag = {"cv2_ransac": cv2.RANSAC, "magsac": cv2.USAC_MAGSAC}[backend]
    H, mask = cv2.findHomography(src.astype(np.float32), dst.astype(np.float32),
                                 flag, thresh)
    mask = mask.ravel().astype(bool) if mask is not None else np.zeros(len(src), bool)
    return H, mask


def estimate_homography(img_src, img_dst, backend="ours", method="sift",
                        ratio=0.75, thresh=4.0, min_inliers=15):
    """EKİP ARAYÜZÜ: iki görüntü arasında H (img_dst ~ H @ img_src).

    Dönüş: (H, inlier_mask, info) — eşleşme yetersizse H = None.
    info: eşleşme sayısı, inlier sayısı, noktalar (görselleştirme için).
    """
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
    """Rapor için: inlier eşleşmeleri yeşil, outlier'ları kırmızı çizer."""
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
