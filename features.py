import csv
import os

import cv2
import numpy as np


def detect_and_describe(img, method="sift", max_features=4000):
    """Anahtar noktaları ve tanımlayıcıları döndürür.

    method: "sift" (varsayılan, daha doğru) veya "orb" (daha hızlı).
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    if method == "sift":
        detector = cv2.SIFT_create(nfeatures=max_features)
    elif method == "orb":
        detector = cv2.ORB_create(nfeatures=max_features)
    else:
        raise ValueError(f"Bilinmeyen yöntem: {method}")
    kps, desc = detector.detectAndCompute(gray, None)
    return kps, desc


def match_features(desc1, desc2, method="sift", ratio=0.75, cross_check=True):
    """kNN (k=2) + Lowe ratio test + isteğe bağlı çift yönlü kontrol.

    Dönüş: cv2.DMatch listesi (queryIdx -> desc1, trainIdx -> desc2).
    """
    if desc1 is None or desc2 is None or len(desc1) < 2 or len(desc2) < 2:
        return []
    norm = cv2.NORM_L2 if method == "sift" else cv2.NORM_HAMMING
    bf = cv2.BFMatcher(norm)

    def ratio_matches(a, b):
        good = {}
        for pair in bf.knnMatch(a, b, k=2):
            if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance:
                good[pair[0].queryIdx] = pair[0]
        return good

    fwd = ratio_matches(desc1, desc2)
    if not cross_check:
        return list(fwd.values())
    bwd = ratio_matches(desc2, desc1)
    return [m for q, m in fwd.items()
            if m.trainIdx in bwd and bwd[m.trainIdx].trainIdx == q]


def matched_points(kps1, kps2, matches):
    """Eşleşmeleri (N,2) float nokta dizilerine çevirir."""
    pts1 = np.float64([kps1[m.queryIdx].pt for m in matches])
    pts2 = np.float64([kps2[m.trainIdx].pt for m in matches])
    return pts1, pts2


def load_matches_csv(path, scale=1.0):
    """Grup 5"""
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    if not rows:
        raise ValueError(f"{path} boş")
    xy = np.float64([[r["x1"], r["y1"], r["x2"], r["y2"]] for r in rows]) * scale
    distance = np.float64([r["distance"] for r in rows])
    img1 = os.path.basename(rows[0]["img1"])
    img2 = os.path.basename(rows[0]["img2"])
    return xy[:, :2], xy[:, 2:], distance, img1, img2
