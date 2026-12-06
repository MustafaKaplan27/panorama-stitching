"""Tests for blend.py (Mohamed).

Run from the project folder:
    python -m pytest tests/test_blend.py -v
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from blend import average_blend, blend, distance_transform, feather_blend  # noqa: E402


def two_overlapping_photos(h=60, w=100, overlap=40, left_value=80, right_value=160):
    """Two "photos" with one flat colour each, on one canvas, they overlap in the middle."""
    W = 2 * w - overlap
    left = np.zeros((h, W, 3), np.uint8)
    right = np.zeros((h, W, 3), np.uint8)
    m_left = np.zeros((h, W), bool)
    m_right = np.zeros((h, W), bool)
    m_left[:, :w] = True
    m_right[:, W - w:] = True
    left[m_left] = left_value
    right[m_right] = right_value
    return [left, right], [m_left, m_right]


# ------------------------------------------------------------ distance transform
def test_distance_transform_is_close_to_opencv():
    """Our chamfer distance must be max ~8% away from OpenCV's exact distance.
    (OpenCV is only used to check our result, the instructor allows this.)"""
    rng = np.random.default_rng(0)
    mask = np.zeros((120, 160), bool)
    mask[10:110, 15:150] = True
    mask &= rng.random(mask.shape) > 0.01          # make some small holes
    ours = distance_transform(mask)
    # Add a False border so the canvas edge is also a border for OpenCV
    padded = np.pad(mask, 1).astype(np.uint8)
    exact = cv2.distanceTransform(padded, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]
    rel = np.abs(ours - exact)[mask] / exact[mask]
    assert rel.max() < 0.09
    assert np.all(ours[~mask] == 0)


def test_distance_transform_simple_case():
    """A line 1 pixel wide. Every pixel is exactly 1 step from a border."""
    mask = np.zeros((5, 7), bool)
    mask[2, 1:6] = True
    d = distance_transform(mask)
    assert np.allclose(d[mask], 1.0)


def test_distance_transform_canvas_edge_counts_as_border():
    mask = np.ones((9, 9), bool)
    d = distance_transform(mask)
    assert d[0, 4] == 1.0          # pixel on the edge
    assert d[4, 4] == 5.0          # centre pixel, 5 steps to the outside


def test_distance_transform_many_masks_at_once():
    _, masks = two_overlapping_photos()
    together = distance_transform(np.stack(masks))
    one_by_one = np.stack([distance_transform(m) for m in masks])
    assert np.allclose(together, one_by_one)


# ------------------------------------------------------------------ blending
def test_outside_all_photos_stays_black():
    imgs, masks = two_overlapping_photos()
    masks[0][:, :5] = False                        # nobody covers the first 5 columns
    imgs[0][:, :5] = 0
    for method in ["naive", "average", "feather"]:
        out = blend(imgs, masks, method=method)
        assert np.all(out[:, :5] == 0), method


def test_identical_photos_give_the_same_photo():
    """If both photos show the same thing, blending must not change it."""
    rng = np.random.default_rng(1)
    img = rng.integers(0, 256, (50, 80, 3), dtype=np.uint8)
    m1 = np.zeros((50, 80), bool)
    m2 = np.zeros((50, 80), bool)
    m1[:, :55] = True
    m2[:, 25:] = True
    a, b = img.copy(), img.copy()
    a[~m1] = 0
    b[~m2] = 0
    for method in ["average", "feather"]:
        out = blend([a, b], [m1, m2], method=method)
        assert np.abs(out.astype(int) - img).max() <= 1, method


def test_average_is_the_mean_in_the_overlap():
    imgs, masks = two_overlapping_photos(left_value=80, right_value=160)
    out = average_blend(imgs, masks)
    overlap = masks[0] & masks[1]
    assert np.all(out[overlap] == 120)


def test_feather_fades_smoothly_from_left_to_right():
    """In the overlap feather must go from the left photo's value to the
    right photo's value step by step, with no jumps."""
    imgs, masks = two_overlapping_photos(h=60, w=100, overlap=40)
    out = feather_blend(imgs, masks).astype(int)
    row = out[30, :, 0]                            # middle row, one channel
    overlap_cols = np.nonzero(masks[0][30] & masks[1][30])[0]
    values = row[overlap_cols]
    assert values[0] < 100 and values[-1] > 140    # starts near 80, ends near 160
    assert np.all(np.diff(values) >= 0)            # never goes backwards
    assert np.abs(np.diff(values)).max() <= 6      # no big jump = no visible seam


def test_grayscale_input_works():
    imgs, masks = two_overlapping_photos()
    gray = [im[..., 0] for im in imgs]
    out = feather_blend(gray, masks)
    assert out.shape == gray[0].shape and out.dtype == np.uint8
