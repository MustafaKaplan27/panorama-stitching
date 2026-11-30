"""RANSAC dayanıklılık deneyleri (Kişi 1 - Geometri).

Bilinen (ground-truth) bir homografi ile görüntüyü bükeriz, gerçek SIFT
eşleşmelerinden temiz bir küme çıkarırız, sonra kontrollü olarak
  (a) yanlış eşleşme (outlier) oranını,
  (b) piksel gürültüsünü
artırıp dört yöntemi karşılaştırırız: bizim RANSAC, bizim LO-RANSAC,
OpenCV RANSAC, MAGSAC.

Metrik: köşe hatası (HPatches standardı) — görüntünün 4 köşesinin tahmin
edilen ve gerçek H ile taşındığı konumlar arasındaki ortalama piksel uzaklığı.
Başarı: köşe hatası < 5 px.

Kullanım:
    python experiments/robustness.py --image data/set1/01.jpg --out results/set1
    python experiments/robustness.py            # sentetik görüntüyle
Çıktılar: outlier_sweep.png, noise_sweep.png ve rapor için tablolar.md
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from features import detect_and_describe, match_features, matched_points  # noqa: E402
from homography import find_homography, ransac_homography, apply_homography  # noqa: E402

# Her yöntem: (src, dst, seed) -> H
BACKENDS = {
    "Bizim RANSAC": lambda s, d, seed: find_homography(s, d, "ours", 4.0, seed)[0],
    "Bizim LO-RANSAC": lambda s, d, seed: ransac_homography(
        s, d, thresh=4.0, seed=seed, local_opt=True)[0],
    "OpenCV RANSAC": lambda s, d, seed: find_homography(s, d, "cv2_ransac", 4.0)[0],
    "MAGSAC": lambda s, d, seed: find_homography(s, d, "magsac", 4.0)[0],
}


def synthetic_image(h=600, w=800, seed=0):
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), 200, np.uint8)
    for _ in range(250):
        c = tuple(int(v) for v in rng.integers(0, 255, 3))
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        if rng.random() < 0.5:
            cv2.circle(img, (x, y), int(rng.integers(5, 40)), c, -1)
        else:
            cv2.rectangle(img, (x, y), (x + int(rng.integers(5, 60)),
                                        y + int(rng.integers(5, 60))), c, -1)
    return cv2.GaussianBlur(img, (3, 3), 0)


def random_gt_homography(w, h, rng, strength=0.15):
    """Köşeleri rastgele oynatarak gerçekçi bir perspektif H üretir."""
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    jitter = rng.uniform(-strength, strength, (4, 2)) * [w, h]
    dst = (src + jitter).astype(np.float32)
    return cv2.getPerspectiveTransform(src, dst).astype(np.float64)


def corner_error(H_est, H_gt, w, h):
    if H_est is None:
        return np.inf
    corners = np.float64([[0, 0], [w, 0], [w, h], [0, h]])
    return float(np.mean(np.linalg.norm(
        apply_homography(H_est, corners) - apply_homography(H_gt, corners), axis=1)))


def clean_correspondences(img, H_gt):
    """Gerçek SIFT eşleşmelerinden GT ile tutarlı olanları döndürür."""
    h, w = img.shape[:2]
    warped = cv2.warpPerspective(img, H_gt, (w, h))
    k1, d1 = detect_and_describe(img)
    k2, d2 = detect_and_describe(warped)
    src, dst = matched_points(k1, k2, match_features(d1, d2))
    ok = np.linalg.norm(apply_homography(H_gt, src) - dst, axis=1) < 1.5
    return src[ok], dst[ok]


def contaminate(src, dst, outlier_ratio, noise_sigma, w, h, rng, n=300):
    """n eşleşme seçer, bir kısmını rastgele yanlış eşleşmeyle değiştirir,
    hepsine Gauss gürültüsü ekler."""
    idx = rng.choice(len(src), min(n, len(src)), replace=False)
    s, d = src[idx].copy(), dst[idx].copy()
    d += rng.normal(0, noise_sigma, d.shape)
    n_out = int(round(outlier_ratio * len(s)))
    out_idx = rng.choice(len(s), n_out, replace=False)
    d[out_idx] = rng.uniform([0, 0], [w, h], (n_out, 2))
    return s, d


def run_sweep(img, values, kind, trials, seed):
    h, w = img.shape[:2]
    rng = np.random.default_rng(seed)
    scenes = []
    for _ in range(trials):
        H_gt = random_gt_homography(w, h, rng)
        src, dst = clean_correspondences(img, H_gt)
        if len(src) >= 50:
            scenes.append((H_gt, src, dst))
    print(f"[{kind}] {len(scenes)} geçerli sahne")

    res = {name: {"err": [], "succ": [], "time": []} for name in BACKENDS}
    for v in values:
        ratio, sigma = (v, 1.0) if kind == "outlier" else (0.3, v)
        acc = {name: ([], [], []) for name in BACKENDS}
        for H_gt, src, dst in scenes:
            s, d = contaminate(src, dst, ratio, sigma, w, h, rng)
            seed = int(rng.integers(1 << 31))   # bizim RANSAC'lar için tekrarlanabilirlik
            for name, estimate in BACKENDS.items():
                t0 = time.perf_counter()
                H = estimate(s, d, seed)
                dt = (time.perf_counter() - t0) * 1000
                e = corner_error(H, H_gt, w, h)
                acc[name][0].append(e)
                acc[name][1].append(e < 5.0)
                acc[name][2].append(dt)
        for name in BACKENDS:
            errs, succ, times = acc[name]
            finite = [e for e in errs if np.isfinite(e)]
            res[name]["err"].append(np.median(finite) if finite else np.nan)
            res[name]["succ"].append(100 * np.mean(succ))
            res[name]["time"].append(np.mean(times))
        line = "  ".join(f"{n}: {res[n]['succ'][-1]:5.1f}% / {res[n]['err'][-1]:6.2f}px"
                         for n in BACKENDS)
        print(f"  {kind}={v:<5} {line}")
    res["n_scenes"] = len(scenes)
    return res


def markdown_tables(values, res, xlabel):
    """Rapor için üç markdown tablosu: başarı, medyan hata, süre."""
    names = list(BACKENDS)
    head = f"| {xlabel} | " + " | ".join(names) + " |\n|---|" + "---|" * len(names) + "\n"
    parts = []
    for key, title, fmt in [("succ", "Başarı oranı (%) [köşe hatası < 5 px]", "{:.1f}"),
                            ("err", "Medyan köşe hatası (px)", "{:.2f}"),
                            ("time", "Ortalama süre (ms)", "{:.1f}")]:
        rows = "".join(f"| {v:g} | " + " | ".join(fmt.format(res[n][key][i]) for n in names)
                       + " |\n" for i, v in enumerate(values))
        parts.append(f"**{title}**\n\n{head}{rows}")
    return "\n".join(parts)


def plot(values, res, xlabel, fname, out_dir):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for name in BACKENDS:
        style = "s--" if "LO" in name else "o-"
        axes[0].plot(values, res[name]["succ"], style, label=name)
        axes[1].plot(values, res[name]["err"], style, label=name)
        axes[2].plot(values, res[name]["time"], style, label=name)
    axes[0].set_ylabel("Başarı oranı (%) [köşe hatası < 5 px]")
    axes[1].set_ylabel("Medyan köşe hatası (px)")
    axes[1].set_yscale("log")
    axes[2].set_ylabel("Ortalama süre (ms)")
    for ax in axes:
        ax.set_xlabel(xlabel)
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    path = os.path.join(out_dir, fname)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("Kaydedildi:", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", help="Test görüntüsü (yoksa sentetik)")
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--out", default="results")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    if args.image:
        img = cv2.imread(args.image)
        if img is None:
            sys.exit(f"Görüntü okunamadı: {args.image}")
        scale = 1000 / max(img.shape[:2])
        if scale < 1:
            img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    else:
        img = synthetic_image()

    source = args.image or "sentetik görüntü"
    outlier_vals = [0.1, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9]
    res_o = run_sweep(img, outlier_vals, "outlier", args.trials, args.seed)
    plot([v * 100 for v in outlier_vals], res_o, "Outlier oranı (%)",
         "outlier_sweep.png", args.out)

    noise_vals = [0, 0.5, 1, 2, 3, 5]
    res_n = run_sweep(img, noise_vals, "noise", args.trials, args.seed)
    plot(noise_vals, res_n, "Gürültü σ (px)  [outlier oranı %30]",
         "noise_sweep.png", args.out)

    path = os.path.join(args.out, "tablolar.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"# Dayanıklılık deneyi — {source}\n\n"
                f"Sahne sayısı: {res_o['n_scenes']} (outlier), {res_n['n_scenes']} (gürültü); "
                f"her sahnede 300 eşleşme, eşik 4 px, seed {args.seed}.\n\n"
                f"## Outlier oranı (gürültü σ = 1 px)\n\n"
                + markdown_tables([v * 100 for v in outlier_vals], res_o, "Outlier (%)")
                + "\n## Gürültü (outlier oranı %30)\n\n"
                + markdown_tables(noise_vals, res_n, "σ (px)"))
    print("Kaydedildi:", path)


if __name__ == "__main__":
    main()
