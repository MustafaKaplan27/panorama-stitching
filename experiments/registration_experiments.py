"""Kişi 2 (kayıt + warping) deneyleri — rapordaki tablolar ve görseller.

    python experiments/registration_experiments.py            # hepsi
    python experiments/registration_experiments.py --only interp focal

Çıktılar: docs/img/reg_*.jpg|png ve ekrana Markdown tablolar.
cv2.warpPerspective burada YALNIZCA karşılaştırma için kullanılır.
"""
import argparse
import os
import sys
import time

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from blend import blend  # noqa: E402
from homography import estimate_homography  # noqa: E402
from registration import (chain_homographies, compute_canvas,  # noqa: E402
                          estimate_focal, estimate_focal_szeliski, focal_residual,
                          image_corners, inlier_pairs, pairwise_homographies,
                          project_points, register, warp_image)
from utils import load_set  # noqa: E402

OUT = os.path.join(ROOT, "docs", "img")
BACKEND = "ours_lo"
SETS = {"set1": os.path.join(ROOT, "data", "set1"), "set2": os.path.join(ROOT, "data", "set2")}


def save_small(path, img, max_w=1600):
    s = min(1.0, max_w / img.shape[1])
    if s < 1:
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    cv2.imwrite(path, img, [cv2.IMWRITE_JPEG_QUALITY, 88])


def psnr(a, b, mask=None):
    d = (a.astype(np.float64) - b.astype(np.float64)) ** 2
    mse = d[mask].mean() if mask is not None else d.mean()
    return 10 * np.log10(255 ** 2 / mse)


def polygon_area(p):
    x, y = p[:, 0], p[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))


# ---------------------------------------------------------------- deney 1
def exp_interp(images, pairwise):
    """İnterpolasyon: bizim bilinear / en yakın komşu / cv2.warpPerspective.
    (a) cv2 ile fark, (b) ileri-geri bükme kaybı (PSNR), (c) süre."""
    print("\n## Deney 1 — İnterpolasyon karşılaştırması (set1, görüntü 01 -> 02 düzlemi)\n")
    img = images[0]
    H = pairwise[0]
    T, shape = compute_canvas([img.shape], [H])
    TH = T @ H
    rows = []
    results = {}
    for name in ("bilinear", "nearest"):
        t = time.perf_counter()
        w, m = warp_image(img, TH, shape, interp=name)
        dt = time.perf_counter() - t
        back, mb = warp_image(w, np.linalg.inv(TH), img.shape[:2], src_mask=m, interp=name)
        results[name] = (w, m)
        rows.append([name, dt, back, mb])
    t = time.perf_counter()
    ref = cv2.warpPerspective(img, TH, (shape[1], shape[0]), flags=cv2.INTER_LINEAR)
    dt_cv = time.perf_counter() - t
    inner = cv2.erode(results["bilinear"][1].astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)

    print("| Yöntem | Süre (s) | cv2 ile ort. mutlak fark | İleri-geri PSNR (dB) |")
    print("|---|---|---|---|")
    for name, dt, back, mb in rows:
        diff = np.abs(results[name][0].astype(int) - ref.astype(int))[inner].mean()
        print(f"| Bizim {name} | {dt:.2f} | {diff:.2f} | {psnr(img, back, mb):.2f} |")
    print(f"| cv2.warpPerspective (INTER_LINEAR) | {dt_cv:.3f} | 0 | — |")

    # Yakınlaştırılmış görsel: kenar bölgesinde merdiven etkisi
    m = results["bilinear"][1]
    ys, xs = np.nonzero(m)
    cy, cx = int(np.median(ys)), int(np.median(xs))
    crop = (slice(cy - 60, cy + 60), slice(cx - 90, cx + 90))
    tiles = [cv2.resize(results[n][0][crop], None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)
             for n in ("nearest", "bilinear")]
    for t_img, label in zip(tiles, ("en yakin komsu", "bilinear")):
        cv2.putText(t_img, label, (12, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 255, 255), 3)
    save_small(os.path.join(OUT, "reg_interp_zoom.jpg"), np.hstack(tiles))


# ---------------------------------------------------------------- deney 2
def exp_focal(name, images, infos, Hs_pair):
    """Odak uzaklığı: Szeliski formülü vs bizim arama yöntemi."""
    pairs = inlier_pairs(infos)
    shape = images[0].shape
    f_sz = estimate_focal_szeliski(Hs_pair, shape)
    f_s, res = estimate_focal(pairs, shape)
    long_side = max(shape[:2])
    fs = np.geomspace(0.25 * long_side, 4 * long_side, 60)
    curve = [focal_residual(pairs, f, shape) for f in fs]
    return f_sz, f_s, res, fs, curve


# ---------------------------------------------------------------- deney 3
def exp_reference(name, images, Hs_pair):
    """Referans seçimi: ilk / orta / son görüntü (düzlemsel warp)."""
    rows = []
    n = len(images)
    for ref in sorted({0, (n - 1) // 2, n - 1}):
        Hs, _ = chain_homographies(images, ref_index=ref, pairwise=Hs_pair)
        try:
            T, (h, w) = compute_canvas([im.shape for im in images], Hs)
        except ValueError:
            rows.append((ref, None, None, None))
            continue
        a0 = images[0].shape[0] * images[0].shape[1]
        stretch = max(polygon_area(project_points(H, image_corners(im.shape))[0]) / a0
                      for H, im in zip(Hs, images))
        rows.append((ref, (w, h), w * h / 1e6, stretch))
    return rows


# ---------------------------------------------------------------- deney 4
def exp_drift(name, images, Hs_pair):
    """Zincir hatası: H_{i->i+2} zincirlenmiş (H_{i+1->i+2} H_{i->i+1}) ile
    doğrudan kestirilen arasındaki köşe farkı (piksel)."""
    out = []
    corners = image_corners(images[0].shape)
    for i in range(len(images) - 2):
        H_direct, mask, info = estimate_homography(images[i], images[i + 2], backend=BACKEND)
        if H_direct is None:
            out.append((i, None, info.get("n_inliers", 0)))
            continue
        H_chain = Hs_pair[i + 1] @ Hs_pair[i]
        p1, _ = project_points(H_chain, corners)
        p2, _ = project_points(H_direct, corners)
        out.append((i, np.linalg.norm(p1 - p2, axis=1).mean(), int(mask.sum())))
    return out


# ---------------------------------------------------------------- deney 5
def exp_warp_models(name, images):
    """Düzlemsel vs silindirik (kayma) vs silindirik (tam H). Panorama görselleri."""
    rows = []
    for warp, model in (("plane", None), ("cylindrical", "homography"), ("cylindrical", "translation")):
        label = warp if model is None else f"{warp}-{model}"
        t = time.perf_counter()
        try:
            warped, masks, info = register(images, warp=warp, backend=BACKEND,
                                           cyl_model=model or "translation")
        except ValueError as e:
            rows.append((label, None, None, None, str(e).split(":")[0]))
            continue
        dt = time.perf_counter() - t
        union = np.logical_or.reduce(masks)
        pano = blend(warped, masks, method="multiband")
        save_small(os.path.join(OUT, f"reg_{name}_{label}.jpg"), pano)
        if label == "cylindrical-translation":
            # blend'e giden maskeler (örtüşmeler koyu) — rapor için
            ov = (np.sum(masks, axis=0) > 1)
            vis = np.zeros(masks[0].shape + (3,), np.uint8)
            colors = [(66, 135, 245), (245, 170, 66), (90, 200, 90), (200, 90, 200),
                      (240, 230, 80), (80, 220, 230)]
            for k, mk in enumerate(masks):
                vis[mk] = colors[k % len(colors)]
            vis[ov] = (vis[ov] * 0.5).astype(np.uint8) + 60
            save_small(os.path.join(OUT, f"reg_{name}_masks.jpg"), vis)
        rows.append((label, union.shape[::-1], union.mean(), dt, info.get("focal")))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None,
                    choices=["interp", "focal", "reference", "drift", "models"])
    args = ap.parse_args()
    todo = set(args.only or ["interp", "focal", "reference", "drift", "models"])
    os.makedirs(OUT, exist_ok=True)

    data = {}
    for name, folder in SETS.items():
        images = load_set(folder)
        Hs_pair, infos = pairwise_homographies(images, backend=BACKEND)
        data[name] = (images, Hs_pair, infos)

    if "interp" in todo:
        exp_interp(data["set1"][0], data["set1"][1])

    if "focal" in todo:
        print("\n## Deney 2 — Odak uzaklığı kestirimi\n")
        print("| Set | Szeliski formülü (px) | Arama yöntemi (px) | Artık hata (px) |")
        print("|---|---|---|---|")
        plt.figure(figsize=(6.4, 3.8))
        for name, (images, Hs_pair, infos) in data.items():
            f_sz, f_s, res, fs, curve = exp_focal(name, images, infos, Hs_pair)
            print(f"| {name} | {f_sz:.0f} | {f_s:.0f} | {res:.2f} |"
                  if f_sz else f"| {name} | bulunamadı | {f_s:.0f} | {res:.2f} |")
            plt.semilogx(fs, curve, label=f"{name} (en iyi f = {f_s:.0f})")
            plt.axvline(f_s, ls="--", lw=0.8, color=plt.gca().lines[-1].get_color())
        plt.xlabel("odak uzaklığı f (piksel, log)")
        plt.ylabel("silindirde kaymadan sapma (px)")
        plt.title("Odak uzaklığı araması")
        plt.legend()
        plt.grid(alpha=0.3, which="both")
        plt.tight_layout()
        plt.savefig(os.path.join(OUT, "reg_focal_search.png"), dpi=150)
        plt.close()

    if "reference" in todo:
        print("\n## Deney 3 — Referans görüntü seçimi (düzlemsel warp)\n")
        print("| Set | Referans | Canvas (G x Y) | Canvas (MP) | En çok gerilen görüntü (alan oranı) |")
        print("|---|---|---|---|---|")
        for name, (images, Hs_pair, _) in data.items():
            for ref, size, mp, stretch in exp_reference(name, images, Hs_pair):
                if size is None:
                    print(f"| {name} | {ref} | gösterilemez (köşe kameranın arkasında) | — | — |")
                else:
                    print(f"| {name} | {ref} | {size[0]} x {size[1]} | {mp:.1f} | {stretch:.1f}x |")

    if "drift" in todo:
        print("\n## Deney 4 — Zincir hatası (i -> i+2)\n")
        print("| Set | Çift | Zincir vs doğrudan, ort. köşe farkı (px) | Doğrudan inlier |")
        print("|---|---|---|---|")
        for name, (images, Hs_pair, _) in data.items():
            for i, err, n_in in exp_drift(name, images, Hs_pair):
                e = "doğrudan H bulunamadı" if err is None else f"{err:.1f}"
                print(f"| {name} | {i:02d} -> {i + 2:02d} | {e} | {n_in} |")

    if "models" in todo:
        print("\n## Deney 5 — Warp modeli\n")
        print("| Set | Model | Canvas (G x Y) | Dolu oran | Süre (s) | f (px) |")
        print("|---|---|---|---|---|---|")
        for name, (images, _, _) in data.items():
            for label, size, fill, dt, f in exp_warp_models(name, images):
                if size is None:
                    print(f"| {name} | {label} | başarısız: {f} | — | — | — |")
                else:
                    fs = f"{f:.0f}" if f else "—"
                    print(f"| {name} | {label} | {size[0]} x {size[1]} | {fill:.2f} | {dt:.1f} | {fs} |")


if __name__ == "__main__":
    main()
