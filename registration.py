"""Multi-view kayıt + warping (Kişi 2).

Girdi : estimate_homography() ile ikili homografiler (homography.py)
Çıktı : her görüntünün referans düzlemine homografisi + bükülmüş görüntüler
"""
import numpy as np

from homography import estimate_homography  # noqa: F401  (Kişi 1'in arayüzü)


def chain_homographies(images, ref_index=None, backend="ours"):
    """TODO (Kişi 2): her görüntü için H_i öyle ki ref ~ H_i @ img_i.

    Öneri: ref = orta görüntü. Komşu çiftler için estimate_homography(img_i, img_{i+1})
    hesapla, referansa doğru çarparak zincirle. Referansın H'si birim matris.
    Dönüş: (Hs listesi, ref_index)
    """
    raise NotImplementedError


def cylindrical_warp(img, focal):
    """TODO (Kişi 2): görüntüyü silindir yüzeyine izdüşür.
    Dönüş: (bükülmüş görüntü, geçerli piksel maskesi)"""
    raise NotImplementedError


def warp_to_canvas(images, Hs):
    """TODO (Kişi 2): tüm görüntüleri ortak canvas'a bük.

    Dönüş: (warped_images, masks)  — Kişi 3'ün blend() fonksiyonuna gider.
    Her biri canvas boyutunda; maskeler bool.
    """
    raise NotImplementedError
