"""Kişi 1'in birim testleri:  python -m pytest tests/  (ya da python tests/test_homography.py)"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from homography import dlt_homography, ransac_homography, apply_homography  # noqa: E402

H_TRUE = np.array([[1.05, 0.08, 30.0],
                   [-0.04, 0.98, 12.0],
                   [2e-4, -1e-4, 1.0]])


def test_dlt_exact():
    rng = np.random.default_rng(0)
    src = rng.uniform(0, 800, (50, 2))
    dst = apply_homography(H_TRUE, src)
    H = dlt_homography(src, dst)
    assert np.allclose(H / H[2, 2], H_TRUE, atol=1e-6)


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
    test_ransac_with_outliers()
    print("Tüm testler geçti")
