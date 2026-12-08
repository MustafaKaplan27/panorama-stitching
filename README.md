# Multi-View Image Registration and Panorama Reconstruction

Robust geometri (SIFT + DLT + RANSAC) ve image fusion (multi-band blending) ile çok görüntülü panorama oluşturma.

## Kurulum
```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt
```


## Çalıştırma
```bash
python main.py data/set1 --warp cylindrical --backend ours_lo --blend multiband
python main.py data/set2 --warp plane --blend feather --gain
python -m pytest tests -v
```

| Modül | Sorumlu | Rapor |
|---|---|---|
| Geometri (`features.py`, `homography.py`) | Kişi 1 | [docs/geometri.md](docs/geometri.md) |
| Kayıt + warping (`registration.py`) | Kişi 2 | [docs/registration.md](docs/registration.md) |
| Blending (`blend.py`) | Kişi 3 | [docs/blending.md](docs/blending.md) |
