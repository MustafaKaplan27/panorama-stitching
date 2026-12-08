"""Kişi 1'in birim testleri:  python -m pytest tests/  (ya da python tests/test_homography.py)"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from homography import (dlt_homography, ransac_homography, apply_homography,  # noqa: E402
                        find_homography)

H_TRUE = np.array([[1.05, 0.08, 30.0],
                   [-0.04, 0.98, 12.0],
                   [2e-4, -1e-4, 1.0]])


def test_dlt_exact():
    rng = np.random.default_rng(0)
    src = rng.uniform(0, 800, (50, 2))
    dst = apply_homography(H_TRUE, src)
    H = dlt_homography(src, dst)
    assert np.allclose(H / H[2, 2], H_TRUE, atol=1e-6)


def test_dlt_minimal_4_points():
    # 4 nokta = minimal örnek (RANSAC'ın her hipotezi böyle üretilir)
    rng = np.random.default_rng(2)
    src = rng.uniform(0, 800, (4, 2))
    H = dlt_homography(src, apply_homography(H_TRUE, src))
    assert np.allclose(H, H_TRUE, atol=1e-6)


def test_dlt_batch_matches_single():
    # Toplu (K,4,2) DLT, tek tek çağırmakla aynı sonucu vermeli
    rng = np.random.default_rng(3)
    src = rng.uniform(0, 800, (5, 4, 2))
    dst = apply_homography(H_TRUE, src.reshape(-1, 2)).reshape(5, 4, 2)
    Hb = dlt_homography(src, dst)
    for k in range(5):
        assert np.allclose(Hb[k], dlt_homography(src[k], dst[k]), atol=1e-8)


def test_lo_ransac_high_outliers():
    # %80 outlier: LO-RANSAC yine de doğru H'yi bulmalı
    rng = np.random.default_rng(4)
    src = rng.uniform(0, 800, (300, 2))
    dst = apply_homography(H_TRUE, src) + rng.normal(0, 1.0, (300, 2))
    out = rng.choice(300, 240, replace=False)
    dst[out] = rng.uniform(0, 800, (240, 2))
    H, mask, info = ransac_homography(src, dst, seed=0, local_opt=True)
    corners = np.array([[0, 0], [800, 0], [800, 600], [0, 600]], float)
    err = np.linalg.norm(apply_homography(H, corners) - apply_homography(H_TRUE, corners), axis=1)
    assert err.mean() < 3.0, err
    assert info["lo_runs"] >= 1


def test_find_homography_ours_lo_backend():
    # Ekip arayüzü: backend="ours_lo" LO-RANSAC'ı çalıştırmalı
    rng = np.random.default_rng(5)
    src = rng.uniform(0, 800, (200, 2))
    dst = apply_homography(H_TRUE, src) + rng.normal(0, 0.5, (200, 2))
    dst[:80] = rng.uniform(0, 800, (80, 2))             # %40 outlier
    H, mask = find_homography(src, dst, backend="ours_lo", seed=0)
    assert mask[80:].mean() > 0.95 and mask[:80].mean() < 0.05
    corners = np.array([[0, 0], [800, 0], [800, 600], [0, 600]], float)
    err = np.linalg.norm(apply_homography(H, corners) - apply_homography(H_TRUE, corners), axis=1)
    assert err.mean() < 2.0, err


def test_load_matches_csv(tmp_path=None):
    # Grup 5'in CSV formatı: noktalar doğru okunmalı, scale uygulanmalı
    import tempfile
    from features import load_matches_csv
    text = ("pair_id,img1,img2,x1,y1,x2,y2,distance\n"
            "p_1_2,own/p_1.png,own/p_2.png,440.00,467.00,239.00,455.00,0.1372\n"
            "p_1_2,own/p_1.png,own/p_2.png,10.00,20.00,30.00,40.00,0.2000\n")
    folder = tempfile.mkdtemp()
    path = os.path.join(folder, "p_1_2.csv")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    src, dst, dist, img1, img2 = load_matches_csv(path, scale=0.5)
    assert np.allclose(src, [[220, 233.5], [5, 10]])
    assert np.allclose(dst, [[119.5, 227.5], [15, 20]])
    assert np.allclose(dist, [0.1372, 0.2])
    assert (img1, img2) == ("p_1.png", "p_2.png")


def test_ransac_with_outliers():
    rng = np.random.default_rng(1)
    src = rng.uniform(0, 800, (300, 2))
    dst = apply_homography(H_TRUE, src) + rng.normal(0, 0.5, (300, 2))
    out = rng.choice(300, 150, replace=False)          # %50 outlier
    dst[out] = rng.uniform(0, 800, (150, 2))
    H, mask, info = ransac_homography(src, dst, seed=0)
    truth = np.ones(300, bool)
    truth[out] = False
    assert (mask == truth).mean() > 0.95
    corners = np.array([[0, 0], [800, 0], [800, 600], [0, 600]], float)
    err = np.linalg.norm(apply_homography(H, corners) - apply_homography(H_TRUE, corners), axis=1)
    assert err.mean() < 2.0, err


if __name__ == "__main__":
    test_dlt_exact()
    test_dlt_minimal_4_points()
    test_dlt_batch_matches_single()
    test_ransac_with_outliers()
    test_find_homography_ours_lo_backend()
    test_load_matches_csv()
    test_lo_ransac_high_outliers()
    print("Tüm testler geçti")
