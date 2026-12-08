"""registration.py testleri (Zehra).

Proje klasöründen çalıştırın:
    python -m pytest tests/test_registration.py -v
"""
import os
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from registration import (bilinear_sample, compose_to_reference, compute_canvas,  # noqa: E402
                          cylindrical_warp, estimate_focal, nearest_sample,
                          project_points, to_cylinder_points, translation,
                          warp_image, warp_to_canvas)


def textured_image(h=80, w=120, seed=0):
    """Rastgele dokulu test görüntüsü (biraz yumuşatılmış)."""
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    return cv2.GaussianBlur(img, (5, 5), 1.0)


def random_homography(rng, scale=0.05, persp=1e-4):
    H = np.eye(3) + rng.normal(0, scale, (3, 3))
    H[2, :2] = rng.normal(0, persp, 2)
    H[:2, 2] = rng.normal(0, 20, 2)
    H[2, 2] = 1.0
    return H


# ------------------------------------------------------------- zincirleme
def test_reference_gets_identity():
    rng = np.random.default_rng(1)
    pairs = [random_homography(rng) for _ in range(4)]
    for ref in range(5):
        Hs = compose_to_reference(pairs, ref)
        assert np.allclose(Hs[ref], np.eye(3))


def test_chaining_matches_known_absolute_poses():
    """Her görüntünün referansa gerçek H'sini biliyoruz; ikililerden
    zincirleyerek aynılarını geri bulmalıyız."""
    rng = np.random.default_rng(2)
    n, ref = 5, 2
    G = [random_homography(rng) for _ in range(n)]     # img_i -> dünya
    truth = [np.linalg.inv(G[ref]) @ g for g in G]     # img_i -> ref
    truth = [t / t[2, 2] for t in truth]
    pairs = [np.linalg.inv(G[i + 1]) @ G[i] for i in range(n - 1)]   # i -> i+1
    Hs = compose_to_reference(pairs, ref)
    for h, t in zip(Hs, truth):
        assert np.allclose(h / h[2, 2], t, atol=1e-8)


def test_bad_reference_index():
    with pytest.raises(ValueError):
        compose_to_reference([np.eye(3)], 5)


# ----------------------------------------------------------------- canvas
def test_canvas_contains_all_corners_with_nonnegative_coords():
    shapes = [(80, 120, 3)] * 3
    Hs = [translation(-100, 10), np.eye(3), translation(90, -30)]
    T, (h, w) = compute_canvas(shapes, Hs)
    for H in Hs:
        pts, _ = project_points(T @ H, np.array([[0, 0], [119, 0], [119, 79], [0, 79]], float))
        assert pts.min() >= -1e-9
        assert pts[:, 0].max() <= w - 1 + 1e-9 and pts[:, 1].max() <= h - 1 + 1e-9
    assert (w, h) == (119 + 190 + 1, 79 + 40 + 1)


def test_canvas_rejects_points_behind_camera():
    H = np.eye(3)
    H[2, 0] = -0.02                     # x > 50'de payda negatif
    with pytest.raises(ValueError):
        compute_canvas([(80, 120, 3)], [H])


# ---------------------------------------------------------- interpolasyon
def test_bilinear_exact_on_integer_positions():
    img = textured_image()
    ys, xs = np.mgrid[0:80, 0:120].astype(float)
    out, valid = bilinear_sample(img, xs, ys)
    assert valid.all()
    assert np.array_equal(out.astype(np.uint8), img)


def test_bilinear_exact_on_linear_ramp():
    """Doğrusal bir fonksiyonu bilinear interpolasyon hatasız üretir."""
    ys, xs = np.mgrid[0:50, 0:60].astype(np.float32)
    ramp = 2.0 * xs + 3.0 * ys
    qx = np.array([0.5, 10.25, 58.9, 59.0])
    qy = np.array([0.5, 20.75, 48.1, 49.0])
    out, valid = bilinear_sample(ramp, qx, qy)
    assert valid.all()
    assert np.allclose(out, 2 * qx + 3 * qy, atol=1e-3)


def test_outside_points_are_invalid():
    img = textured_image()
    out, valid = bilinear_sample(img, np.array([-0.5, 119.5, 10.0]), np.array([5.0, 5.0, 80.0]))
    assert not valid.any()
    out, valid = nearest_sample(img, np.array([-0.6, 119.6]), np.array([5.0, 5.0]))
    assert not valid.any()


# ---------------------------------------------------------------- warping
def test_identity_warp_returns_same_image():
    img = textured_image()
    w, m = warp_image(img, np.eye(3), img.shape[:2])
    assert m.all()
    assert np.array_equal(w, img)


def test_integer_translation_is_exact():
    img = textured_image()
    w, m = warp_image(img, translation(7, 5), (100, 140))
    assert np.array_equal(w[5:85, 7:127], img)
    assert m[5:85, 7:127].all() and m.sum() == 80 * 120


def test_matches_opencv_warpPerspective():
    """Karşılaştırma (yalnızca testte): bizim bilinear warp ile
    cv2.warpPerspective(INTER_LINEAR) geçerli bölgede neredeyse aynı olmalı."""
    rng = np.random.default_rng(3)
    img = textured_image(120, 160)
    H = random_homography(rng, scale=0.03, persp=2e-4)
    H[:2, 2] = [15, 10]
    ours, m = warp_image(img, H, (160, 220))
    ref = cv2.warpPerspective(img, H, (220, 160), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT)
    inner = cv2.erode(m.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    diff = np.abs(ours.astype(int) - ref.astype(int))[inner]
    assert diff.mean() < 1.0 and diff.max() <= 3


def test_warp_to_canvas_output_contract():
    """blend.py'nin beklediği: aynı boyut, bool maske, maske dışı siyah."""
    imgs = [textured_image(seed=s) for s in range(3)]
    Hs = [translation(-80, 0), np.eye(3), translation(80, 4)]
    warped, masks = warp_to_canvas(imgs, Hs)
    shape = masks[0].shape
    for w, m in zip(warped, masks):
        assert w.shape[:2] == shape and m.shape == shape
        assert w.dtype == np.uint8 and m.dtype == bool
        assert (w[~m] == 0).all()
    assert np.logical_or.reduce(masks).sum() > 0


# ------------------------------------------------------ silindirik + odak
def test_cylindrical_center_column_unchanged_and_mask():
    img = textured_image(81, 121)
    out, mask = cylindrical_warp(img, focal=150.0)
    assert out.shape[0] == 81 and mask.shape == out.shape[:2]
    c_out, c_in = (out.shape[1] - 1) // 2, 60
    assert np.array_equal(out[:, c_out], img[:, c_in])     # merkez sütun aynen kalır
    assert (out[~mask] == 0).all()
    assert out.shape[1] < img.shape[1]                     # silindir daha dar


def test_estimate_focal_recovers_true_focal():
    """Saf dönen kamerayı simüle et: K R K^-1 ile eşleşmeler üret, gerçek f'yi bul."""
    f_true, w, h = 700.0, 900, 1200
    K = np.array([[f_true, 0, (w - 1) / 2], [0, f_true, (h - 1) / 2], [0, 0, 1]])
    rng = np.random.default_rng(4)
    pairs = []
    for ang in (0.35, 0.4, 0.3):
        c, s = np.cos(ang), np.sin(ang)
        R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        H = K @ R @ np.linalg.inv(K)
        src = rng.uniform([0, 0], [w * 0.5, h], (300, 2))
        dst, _ = project_points(H, src)
        pairs.append((src, dst + rng.normal(0, 0.5, dst.shape)))
    f_est, res = estimate_focal(pairs, (h, w))
    assert abs(f_est - f_true) / f_true < 0.05
    # doğru f'de silindir üzerinde fark saf kayma olmalı
    a, b = pairs[0]
    d = to_cylinder_points(b, f_true, (h, w)) - to_cylinder_points(a, f_true, (h, w))
    assert np.std(d, axis=0).max() < 2.0
