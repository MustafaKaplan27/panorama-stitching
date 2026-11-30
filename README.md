# Multi-View Image Registration and Panorama Reconstruction

Robust geometri (SIFT + DLT + RANSAC) ve image fusion (multi-band blending) ile çok görüntülü panorama oluşturma.

## Kurulum
```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt
```

## Klasör yapısı
| Dosya | Sorumlu | İçerik |
|---|---|---|
| `features.py` | Kişi 1 | SIFT/ORB, kNN + ratio test + çift yönlü eşleştirme |
| `homography.py` | Kişi 1 | Normalize DLT, kendi RANSAC'ımız, `estimate_homography()` |
| `experiments/robustness.py` | Kişi 1 | Outlier / gürültü deneyleri (bizim RANSAC vs OpenCV vs MAGSAC) |
| `experiments/pairwise_demo.py` | Kişi 1 | İki foto arasında eşleşme görseli + hizalama kontrolü |
| `registration.py` | Kişi 2 | Homografi zinciri, silindirik warping, canvas |
| `blend.py` | Kişi 3 | Naive / feather / Laplacian multi-band blending, gain telafisi |
| `utils.py` | Ortak | Görüntü yükleme (otomatik küçültme) |
| `main.py` | Ortak | Uçtan uca panorama |
| `data/setX/` | Ortak | Fotoğraflar, **soldan sağa** `01.jpg, 02.jpg, ...` |


