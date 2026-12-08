"""Multi-view kayıt + warping (Kişi 2 — Zehra).

Girdi : estimate_homography() ile ikili homografiler (homography.py, Kişi 1)
Çıktı : her görüntünün referans düzlemine homografisi + ortak canvas'a
        bükülmüş görüntüler ve maskeler (blend.py, Kişi 3)

Konvansiyon (ekip): dst ~ H @ src. Buradaki Hs[i] için:  ref ~ Hs[i] @ img_i.

Sıfırdan yazılanlar: homografi zincirleme, canvas hesabı, ters eşleme (inverse
mapping), bilinear / en yakın komşu interpolasyon, silindirik izdüşüm, odak
uzaklığı kestirimi. cv2.warpPerspective / cv2.remap KULLANILMAZ (yalnızca
experiments/ altında karşılaştırma için).
"""
import numpy as np

from homography import estimate_homography  # Kişi 1'in arayüzü


# --------------------------------------------------------------------- yardımcı
def _normalize_H(H):
    """Ölçeği sabitle: H[2,2] = 1 (H ile kH aynı dönüşüm)."""
    return H / H[2, 2]


def translation(tx, ty):
    """Öteleme matrisi: (x, y) -> (x + tx, y + ty)."""
    return np.array([[1.0, 0.0, tx], [0.0, 1.0, ty], [0.0, 0.0, 1.0]])


def image_corners(shape):
    """(h, w, ...) görüntünün 4 köşesi, (4, 2) [x, y]. Piksel merkezleri 0..w-1."""
    h, w = shape[:2]
    return np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], float)


def project_points(H, pts):
    """(N,2) noktalara H uygular. (N,2) noktalar ve homojen payda w döner.

    w <= 0 olan nokta kameranın "arkasına" düşer: düzlemsel panoramada
    gösterilemez (görüş açısı ~180°'ye yaklaşınca olur).
    """
    ph = np.hstack([pts, np.ones((len(pts), 1))]) @ H.T
    w = ph[:, 2]
    return ph[:, :2] / w[:, None], w


# ------------------------------------------------------------ 1) zincirleme
def pairwise_homographies(images, backend="ours", **kwargs):
    """Komşu çiftler için H_{i -> i+1}  (img_{i+1} ~ H @ img_i).

    Dönüş: (Hs_pair, infos)  — len = N-1. Bir çift başarısızsa ValueError.
    """
    Hs_pair, infos = [], []
    for i in range(len(images) - 1):
        H, mask, info = estimate_homography(images[i], images[i + 1],
                                            backend=backend, **kwargs)
        if H is None:
            raise ValueError(
                f"Görüntü {i} ile {i + 1} arasında homografi bulunamadı "
                f"(eşleşme: {info.get('n_matches')}, inlier: {info.get('n_inliers', 0)}). "
                "Örtüşme az ya da sahne dokusuz olabilir.")
        info["inlier_mask"] = mask
        Hs_pair.append(_normalize_H(H))
        infos.append(info)
    return Hs_pair, infos


def compose_to_reference(Hs_pair, ref_index):
    """İkili homografileri referansa zincirle.

    Hs_pair[k] = H_{k -> k+1}.  Sonuç Hs[i] öyle ki ref ~ Hs[i] @ img_i.

      i <  ref :  Hs[i] = H_{ref-1->ref} ... H_{i+1->i+2} H_{i->i+1}
      i == ref :  I
      i >  ref :  Hs[i] = H_{ref->ref+1}^-1 ... H_{i-1->i}^-1
    """
    n = len(Hs_pair) + 1
    if not 0 <= ref_index < n:
        raise ValueError(f"ref_index {ref_index}, 0..{n - 1} aralığında olmalı")
    Hs = [None] * n
    Hs[ref_index] = np.eye(3)
    for i in range(ref_index - 1, -1, -1):          # sola doğru
        Hs[i] = _normalize_H(Hs[i + 1] @ Hs_pair[i])
    for i in range(ref_index + 1, n):               # sağa doğru
        Hs[i] = _normalize_H(Hs[i - 1] @ np.linalg.inv(Hs_pair[i - 1]))
    return Hs


def chain_homographies(images, ref_index=None, backend="ours", pairwise=None):
    """Her görüntü için H_i öyle ki ref ~ H_i @ img_i.

    ref_index None ise orta görüntü seçilir: uçlara doğru biriken bozulma
    (perspektif gerilmesi + zincir hatası) iki yana eşit dağılır.
    pairwise: önceden hesaplanmış H_{i->i+1} listesi (deneylerde tekrar
    hesaplamamak için). Dönüş: (Hs listesi, ref_index)
    """
    if ref_index is None:
        ref_index = (len(images) - 1) // 2
    if len(images) == 1:
        return [np.eye(3)], 0
    if pairwise is None:
        pairwise, _ = pairwise_homographies(images, backend=backend)
    return compose_to_reference(pairwise, ref_index), ref_index


# --------------------------------------------------------------- 2) canvas
def compute_canvas(shapes, Hs, max_pixels=60e6):
    """Tüm görüntüleri içine alan canvas.

    Her görüntünün köşeleri H ile referans düzlemine taşınır; min/max sınırları
    canvas'ı verir. Negatif koordinatlar için T ötelemesi eklenir, böylece
    canvas'taki piksel = T @ H @ kaynak piksel.

    Dönüş: (T, (canvas_h, canvas_w))
    """
    all_pts = []
    for shape, H in zip(shapes, Hs):
        pts, w = project_points(H, image_corners(shape))
        if np.any(w <= 1e-8):
            raise ValueError(
                "Bir görüntünün köşesi referans düzleminin arkasına düşüyor: görüş "
                "açısı düzlemsel panorama için çok geniş. Silindirik warp kullanın "
                "(--warp cylindrical) ya da referansı ortaya alın.")
        all_pts.append(pts)
    all_pts = np.vstack(all_pts)
    x_min, y_min = np.floor(all_pts.min(axis=0))
    x_max, y_max = np.ceil(all_pts.max(axis=0))
    W, Hc = int(x_max - x_min) + 1, int(y_max - y_min) + 1
    if W * Hc > max_pixels:
        raise ValueError(
            f"Canvas çok büyük ({W}x{Hc}). Uçtaki görüntüler aşırı geriliyor; "
            "silindirik warp kullanın ya da daha az görüntüyle deneyin.")
    return translation(-x_min, -y_min), (Hc, W)


# --------------------------------------------------------- 3) interpolasyon
def bilinear_sample(img, xs, ys):
    """img'yi kesirli (xs, ys) konumlarında bilinear interpolasyonla örnekle.

    Bir (x, y) için x0 = floor(x), a = x - x0 (aynısı y için):
        I = (1-a)(1-b) I[y0,x0] + a(1-b) I[y0,x0+1]
          + (1-a) b   I[y0+1,x0] + a b    I[y0+1,x0+1]
    Geçerli bölge: 0 <= x <= w-1, 0 <= y <= h-1.

    Dönüş: (değerler float32 (..., C), geçerli maske bool)
    """
    h, w = img.shape[:2]
    valid = (xs >= 0) & (xs <= w - 1) & (ys >= 0) & (ys <= h - 1)
    xs = np.clip(xs, 0, w - 1)
    ys = np.clip(ys, 0, h - 1)
    # Sağ/alt kenarda x0+1 taşmasın: x0 en fazla w-2 (o zaman a = 1 olur).
    x0 = np.minimum(np.floor(xs).astype(np.int64), max(w - 2, 0))
    y0 = np.minimum(np.floor(ys).astype(np.int64), max(h - 2, 0))
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    a = (xs - x0).astype(np.float32)
    b = (ys - y0).astype(np.float32)

    src = img.astype(np.float32)
    if src.ndim == 3:
        a, b = a[..., None], b[..., None]
    out = ((1 - a) * (1 - b) * src[y0, x0] + a * (1 - b) * src[y0, x1]
           + (1 - a) * b * src[y1, x0] + a * b * src[y1, x1])
    return out, valid


def nearest_sample(img, xs, ys):
    """En yakın komşu: en yakın pikselin değeri (karşılaştırma için)."""
    h, w = img.shape[:2]
    xi = np.rint(xs).astype(np.int64)
    yi = np.rint(ys).astype(np.int64)
    valid = (xi >= 0) & (xi <= w - 1) & (yi >= 0) & (yi <= h - 1)
    out = img[np.clip(yi, 0, h - 1), np.clip(xi, 0, w - 1)].astype(np.float32)
    return out, valid


_SAMPLERS = {"bilinear": bilinear_sample, "nearest": nearest_sample}


# ------------------------------------------------------------ 4) warping
def warp_image(img, H, out_shape, src_mask=None, interp="bilinear", chunk_rows=256):
    """img'yi H ile out_shape (h, w) boyutlu canvas'a bük — TERS EŞLEME.

    İleri eşlemede (kaynak -> hedef) hedefte delikler kalır. Bunun yerine
    hedefteki HER piksel (u, v) için kaynaktaki karşılığı H^-1 ile bulunur,
    değer orada interpolasyonla okunur:  [x, y, 1]^T ~ H^-1 [u, v, 1]^T

    Hız/bellek için yalnızca görüntünün düştüğü dikdörtgen taranır ve satır
    blokları halinde işlenir.

    src_mask: kaynakta geçerli pikseller (ör. silindirik warp sonrası). None ise
    tüm kaynak geçerli. Dönüş: (warped uint8, mask bool)
    """
    Hc, Wc = out_shape
    warped = np.zeros((Hc, Wc) + img.shape[2:], np.uint8)
    mask = np.zeros((Hc, Wc), bool)
    sample = _SAMPLERS[interp]
    Hinv = np.linalg.inv(H)

    # Görüntünün canvas'ta kapladığı dikdörtgen (köşelerin sınırları).
    pts, _ = project_points(H, image_corners(img.shape))
    x_lo = max(int(np.floor(pts[:, 0].min())), 0)
    x_hi = min(int(np.ceil(pts[:, 0].max())), Wc - 1)
    y_lo = max(int(np.floor(pts[:, 1].min())), 0)
    y_hi = min(int(np.ceil(pts[:, 1].max())), Hc - 1)
    if x_lo > x_hi or y_lo > y_hi:
        return warped, mask

    us = np.arange(x_lo, x_hi + 1, dtype=np.float64)
    m_src = None if src_mask is None else src_mask.astype(np.float32)
    for r0 in range(y_lo, y_hi + 1, chunk_rows):
        r1 = min(r0 + chunk_rows, y_hi + 1)
        vs = np.arange(r0, r1, dtype=np.float64)
        U, V = np.meshgrid(us, vs)
        # Ters eşleme: canvas (u, v) -> kaynak (x, y)
        den = Hinv[2, 0] * U + Hinv[2, 1] * V + Hinv[2, 2]
        den_ok = den > 1e-12
        den = np.where(den_ok, den, 1.0)
        X = (Hinv[0, 0] * U + Hinv[0, 1] * V + Hinv[0, 2]) / den
        Y = (Hinv[1, 0] * U + Hinv[1, 1] * V + Hinv[1, 2]) / den

        vals, valid = sample(img, X, Y)
        valid &= den_ok
        if m_src is not None:
            # Maskeyi de aynı şekilde örnekle; kenarda siyah sızmasın diye
            # yalnızca tamamen geçerli komşulukları kabul et.
            mv, _ = sample(m_src, X, Y)
            valid &= mv > 0.999
        block = np.clip(np.rint(vals), 0, 255).astype(np.uint8)
        block[~valid] = 0
        warped[r0:r1, x_lo:x_hi + 1] = block
        mask[r0:r1, x_lo:x_hi + 1] = valid
    return warped, mask


def warp_to_canvas(images, Hs, src_masks=None, interp="bilinear", return_offset=False):
    """Tüm görüntüleri ortak canvas'a bük.

    Dönüş: (warped_images, masks)  — Kişi 3'ün blend() fonksiyonuna gider.
    Her biri canvas boyutunda; maskeler bool; maske dışı siyah.
    return_offset=True ise ayrıca canvas ötelemesi T döner.
    """
    T, out_shape = compute_canvas([im.shape for im in images], Hs)
    if src_masks is None:
        src_masks = [None] * len(images)
    warped, masks = [], []
    for img, H, sm in zip(images, Hs, src_masks):
        w_img, m = warp_image(img, T @ H, out_shape, src_mask=sm, interp=interp)
        warped.append(w_img)
        masks.append(m)
    if return_offset:
        return warped, masks, T
    return warped, masks


# ------------------------------------------------- 5) silindirik izdüşüm
def cylindrical_warp(img, focal, interp="bilinear"):
    """Görüntüyü yarıçapı f olan silindir yüzeyine izdüşür (ters eşleme).

    Kamera yalnızca dikey eksen etrafında dönüyorsa, silindir üzerinde bu dönme
    yatay bir KAYMAYA dönüşür. Düzlemsel panoramadaki uçlarda aşırı gerilme
    olmaz, geniş açılı panorama mümkün olur.

    Çıktı pikseli (xc, yc), merkez (cx, cy):
        theta = (xc - cx) / f ,  h = (yc - cy) / f
        Silindirdeki 3B nokta: (sin theta, h, cos theta)
        Görüntü düzlemine:  x = f * tan(theta) + cx ,  y = f * h / cos(theta) + cy
    Çıktı genişliği, görüntünün kenarlarının açısına göre seçilir.

    Dönüş: (bükülmüş görüntü, geçerli piksel maskesi)
    """
    h, w = img.shape[:2]
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    theta_max = np.arctan(cx / focal)               # görüntü kenarının açısı
    out_w = int(np.ceil(2 * focal * theta_max)) + 1
    if (out_w - w) % 2:          # merkezler tam sayı farkla hizalansın
        out_w += 1
    ocx = (out_w - 1) / 2.0

    xs_out = np.arange(out_w, dtype=np.float64)
    ys_out = np.arange(h, dtype=np.float64)
    XC, YC = np.meshgrid(xs_out, ys_out)
    theta = (XC - ocx) / focal
    hh = (YC - cy) / focal
    X = focal * np.tan(theta) + cx
    Y = focal * hh / np.cos(theta) + cy

    vals, valid = _SAMPLERS[interp](img, X, Y)
    out = np.clip(np.rint(vals), 0, 255).astype(np.uint8)
    out[~valid] = 0
    return out, valid


def _focals_from_H(H):
    """Bir homografiden odak uzaklığı adayları (Szeliski & Shum 1997).

    Kamera yalnızca dönüyorsa ve koordinatlar görüntü merkezine göreyse
    H = K R K^-1, K = diag(f, f, 1). R'nin sütun/satırlarının dik ve birim
    olması f'ye iki denklem verir. Dönüş: (f0, f1) — bulunamazsa None.
    """
    h = (H / H[2, 2]).ravel()

    def solve(d1, d2, v1, v2):
        if v1 < v2:
            v1, v2 = v2, v1
        if v1 > 0 and v2 > 0:
            return np.sqrt(v1 if abs(d1) > abs(d2) else v2)
        if v1 > 0:
            return np.sqrt(v1)
        return None

    d1 = h[6] * h[7]
    d2 = (h[7] - h[6]) * (h[7] + h[6])
    v1 = -(h[0] * h[1] + h[3] * h[4]) / d1 if d1 != 0 else -1
    v2 = (h[0] ** 2 + h[3] ** 2 - h[1] ** 2 - h[4] ** 2) / d2 if d2 != 0 else -1
    f1 = solve(d1, d2, v1, v2)

    d1 = h[0] * h[3] + h[1] * h[4]
    d2 = h[0] ** 2 + h[1] ** 2 - h[3] ** 2 - h[4] ** 2
    v1 = -h[2] * h[5] / d1 if d1 != 0 else -1
    v2 = (h[5] ** 2 - h[2] ** 2) / d2 if d2 != 0 else -1
    f0 = solve(d1, d2, v1, v2)
    return f0, f1


def estimate_focal_szeliski(Hs_pair, shape):
    """İkili homografilerden odak uzaklığı (piksel), Szeliski formülüyle.
    Her çiftin sqrt(f0*f1)'i alınır, medyan döner; bulunamazsa None.

    NOT: Formül "kamera yalnızca dönüyor" varsayımına dayanır. Fotoğrafçı
    kendi etrafında dönüp kamerayı da kaydırırsa (paralaks) ve eşleşmeler yakın
    bir düzlemde (ör. yer) toplanırsa H bir düzlem homografisi olur ve sonuç
    anlamsızlaşır (set1'de ~312 px bulundu, bkz. docs/registration.md).
    """
    h, w = shape[:2]
    C = translation(-(w - 1) / 2.0, -(h - 1) / 2.0)  # merkeze göre koordinat
    Cinv = np.linalg.inv(C)
    fs = []
    for H in Hs_pair:
        f0, f1 = _focals_from_H(C @ H @ Cinv)
        if f0 is not None and f1 is not None:
            fs.append(np.sqrt(f0 * f1))
    return float(np.median(fs)) if fs else None


def to_cylinder_points(pts, focal, shape):
    """Noktaları silindir koordinatlarına taşı (merkeze göre, cylindrical_warp
    ile aynı formülün ileri yönü):
        x_c = f * atan((x - cx) / f)
        y_c = f * (y - cy) / sqrt((x - cx)^2 + f^2)
    """
    h, w = shape[:2]
    x = pts[:, 0] - (w - 1) / 2.0
    y = pts[:, 1] - (h - 1) / 2.0
    return np.column_stack([focal * np.arctan2(x, focal),
                            focal * y / np.sqrt(x ** 2 + focal ** 2)])


def focal_residual(pairs, focal, shape):
    """Bir f için uyumsuzluk: doğru f'de, yalnızca dönen kamerada komşu
    görüntülerin silindir koordinatları SADECE bir kaymayla farklıdır.
    Her çift için medyan kayma çıkarılır, kalan uzaklıkların medyanı alınır;
    çiftlerin ortalaması döner (piksel)."""
    r = []
    for src, dst in pairs:
        d = to_cylinder_points(dst, focal, shape) - to_cylinder_points(src, focal, shape)
        r.append(np.median(np.linalg.norm(d - np.median(d, axis=0), axis=1)))
    return float(np.mean(r))


def estimate_focal(pairs, shape, lo=0.25, hi=4.0, n=40):
    """Odak uzaklığını arama ile kestir (silindir üzerinde "en saf kayma").

    pairs: her komşu çift için (src_inliers, dst_inliers) nokta dizileri.
    Önce [lo, hi] x uzun kenar aralığında logaritmik ızgara, sonra en iyinin
    çevresinde ince ızgara. Dönüş: (f, artık hata piksel)
    """
    long_side = max(shape[:2])
    fs = np.geomspace(lo * long_side, hi * long_side, n)
    res = np.array([focal_residual(pairs, f, shape) for f in fs])
    k = int(np.argmin(res))
    fine = np.linspace(fs[max(k - 1, 0)], fs[min(k + 1, n - 1)], 41)
    res_f = np.array([focal_residual(pairs, f, shape) for f in fine])
    k = int(np.argmin(res_f))
    return float(fine[k]), float(res_f[k])


def inlier_pairs(infos):
    """pairwise_homographies() bilgilerinden (src_inliers, dst_inliers) listesi."""
    return [(i["src"][i["inlier_mask"]], i["dst"][i["inlier_mask"]]) for i in infos]


# ---------------------------------------------------------- 6) uçtan uca
def translation_from_inliers(infos):
    """Silindirik görüntüler arası model: SAF KAYMA. Her çift için RANSAC
    inlier'larının (dst - src) farklarının medyanı (aykırı değerlere dayanıklı).
    Dönüş: H_{i->i+1} öteleme matrisleri."""
    Hs = []
    for src, dst in inlier_pairs(infos):
        tx, ty = np.median(dst - src, axis=0)
        Hs.append(translation(tx, ty))
    return Hs


def register(images, warp="plane", backend="ours", ref_index=None, focal=None,
             interp="bilinear", cyl_model="translation"):
    """main.py için tek çağrı: kayıt + warping.

    warp="plane"       : homografilerle referans düzlemine.
    warp="cylindrical" : önce her görüntü silindire, sonra komşular arası model:
                         cyl_model="translation" (varsayılan, dönme = kayma) ya da
                         "homography" (tam H; deneylerde karşılaştırma için).
    Dönüş: (warped, masks, info)
    """
    info = {}
    if warp == "plane":
        Hs, ref = chain_homographies(images, ref_index, backend)
        warped, masks = warp_to_canvas(images, Hs, interp=interp)
    elif warp == "cylindrical":
        if focal is None:
            _, infos = pairwise_homographies(images, backend=backend)
            focal, _ = estimate_focal(inlier_pairs(infos), images[0].shape)
        cyl = [cylindrical_warp(im, focal, interp) for im in images]
        cyl_imgs = [c[0] for c in cyl]
        cyl_masks = [c[1] for c in cyl]
        if cyl_model == "translation":
            _, cinfos = pairwise_homographies(cyl_imgs, backend=backend)
            Hs, ref = chain_homographies(cyl_imgs, ref_index,
                                         pairwise=translation_from_inliers(cinfos))
        else:                                   # "homography": tam H (deney için)
            Hs, ref = chain_homographies(cyl_imgs, ref_index, backend)
        warped, masks = warp_to_canvas(cyl_imgs, Hs, src_masks=cyl_masks, interp=interp)
        info["focal"] = focal
    else:
        raise ValueError("warp 'plane' ya da 'cylindrical' olmalı")
    info.update(Hs=Hs, ref=ref, canvas=masks[0].shape)
    return warped, masks, info
