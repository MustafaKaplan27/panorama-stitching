"""Image fusion / blending (Kişi 3).

Girdi : warp_to_canvas() çıktısı — canvas boyutunda görüntüler + bool maskeler
Çıktı : tek panorama görüntüsü
"""
import numpy as np


def blend(warped_images, masks, method="multiband"):
    """method: "naive" | "feather" | "multiband"."""
    if method == "naive":
        return naive_blend(warped_images, masks)
    if method == "feather":
        return feather_blend(warped_images, masks)
    if method == "multiband":
        return multiband_blend(warped_images, masks)
    raise ValueError(method)


def naive_blend(warped_images, masks):
    """Baseline: sonraki görüntü öncekinin üstüne yazar (hazır, değiştirme)."""
    out = np.zeros_like(warped_images[0])
    for img, m in zip(warped_images, masks):
        out[m] = img[m]
    return out


def feather_blend(warped_images, masks):
    """TODO (Kişi 3): distance transform ağırlıklarıyla doğrusal harmanlama."""
    raise NotImplementedError


def multiband_blend(warped_images, masks, levels=5):
    """TODO (Kişi 3): Laplacian piramidi ile multi-band blending."""
    raise NotImplementedError


def gain_compensation(warped_images, masks):
    """TODO (Kişi 3, opsiyonel): örtüşme bölgelerinde parlaklık eşitleme."""
    raise NotImplementedError
