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

## Ekip arayüzü (değiştirmeden önce konuşun)
```python
# homography.py (Kişi 1)  —  konvansiyon: dst ~ H @ src
H, inlier_mask, info = estimate_homography(img_src, img_dst, backend="ours")
#   backend: "ours" | "cv2_ransac" | "magsac"

# registration.py (Kişi 2)
Hs, ref_index = chain_homographies(images, backend="ours")   # ref ~ Hs[i] @ img_i
warped, masks = warp_to_canvas(images, Hs)                     # canvas boyutunda, bool maskeler

# blend.py (Kişi 3)
pano = blend(warped, masks, method="multiband")               # "naive" | "feather" | "multiband"
```
Kişi 2 ve 3, Kişi 1'in kodu hazır olmadan `backend="cv2_ransac"` ile çalışabilir.

## Çalıştırma
```bash
python tests/test_homography.py                                   # birim testler
python experiments/pairwise_demo.py data/set1/01.jpg data/set1/02.jpg
python experiments/robustness.py --image data/set1/01.jpg --trials 10
python main.py data/set1 --backend ours --blend multiband         # 2. ve 3. kısım bitince
```
Çıktılar `results/` klasörüne yazılır (git'e girmez).

## Git kuralları
- Herkes kendi dosyasında çalışır, `main` dalına küçük ve sık commit atar.
- Push'tan önce `git pull --rebase`.
- Fotoğrafları orijinal boyutta `data/` altına koyun (WhatsApp'tan değil, Drive/kablo ile aktarın).
