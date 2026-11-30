# Geometri: Özellik Eşleştirme ve Sağlam Homografi Kestirimi

*Sorumlu: Kişi 1 — kod: `features.py`, `homography.py`, `experiments/robustness.py`*

## 1. Yöntem

### 1.1 Özellik çıkarımı ve eşleştirme

Her görüntüde SIFT (varsayılan) ya da ORB anahtar noktaları ve tanımlayıcıları çıkarılır. Eşleştirmede üç adım vardır:

1. **kNN (k = 2):** Her tanımlayıcı için diğer görüntüdeki en yakın iki komşu bulunur (SIFT için L2, ORB için Hamming uzaklığı).
2. **Lowe oran testi:** En yakın komşu, ikinciden belirgin biçimde yakın değilse eşleşme belirsizdir ve atılır:
   $$d_1 < 0.75 \cdot d_2$$
3. **Çift yönlü kontrol:** 1→2 yönünde $i \to j$ eşleşmesi, ancak 2→1 yönünde de $j \to i$ çıkıyorsa tutulur.

Bu adımlar outlier oranını azaltır, ama sıfırlamaz. Kalan yanlış eşleşmeleri RANSAC ayıklar.

### 1.2 Homografi ve konvansiyon

İki görüntü arasındaki düzlemsel dönüşüm, 8 serbestlik dereceli 3×3 bir $H$ matrisidir. Homojen koordinatlarda:

$$\mathbf{x}' \sim H\,\mathbf{x}, \qquad
\begin{bmatrix} u \\ v \\ 1 \end{bmatrix} \sim
\begin{bmatrix} h_{11} & h_{12} & h_{13} \\ h_{21} & h_{22} & h_{23} \\ h_{31} & h_{32} & h_{33} \end{bmatrix}
\begin{bmatrix} x \\ y \\ 1 \end{bmatrix}$$

Ekip konvansiyonu **dst ~ H @ src**'dir: $H$, kaynak görüntüdeki noktayı hedef görüntüye taşır. Kartezyen koordinatlar:

$$u = \frac{h_{11}x + h_{12}y + h_{13}}{h_{31}x + h_{32}y + h_{33}}, \qquad
v = \frac{h_{21}x + h_{22}y + h_{23}}{h_{31}x + h_{32}y + h_{33}}$$

### 1.3 DLT (Direct Linear Transform)

Paydalar karşı tarafa geçirilince her eşleşme $h = (h_{11}, \dots, h_{33})^T$ için **iki doğrusal denklem** verir:

$$\begin{bmatrix}
-x & -y & -1 & 0 & 0 & 0 & ux & uy & u \\
0 & 0 & 0 & -x & -y & -1 & vx & vy & v
\end{bmatrix} h = \mathbf{0}$$

$N$ eşleşmenin satırları alt alta yazılınca $2N \times 9$ boyutlu bir $A$ matrisi elde edilir ve $A h = 0$ çözülür. $H$ ölçekten bağımsız olduğu için $\|h\| = 1$ kısıtı konur:

$$\min_{h} \|A h\|^2 \quad \text{öyle ki} \quad \|h\| = 1$$

Çözüm, $A = U \Sigma V^T$ tekil değer ayrışımında **en küçük tekil değere karşılık gelen sağ tekil vektördür** (V'nin son sütunu). $H$ 8 serbestlik dereceli olduğundan en az **4 eşleşme** gerekir. Daha fazla eşleşme varsa aynı yöntem en küçük kareler çözümü verir. Son olarak $H$, $h_{33} = 1$ olacak şekilde ölçeklenir.

> **Uygulama notu:** 4 noktada $A$ matrisi 8×9 boyutundadır. `np.linalg.svd(..., full_matrices=False)` bu durumda 9. tekil vektörü hiç döndürmez, dolayısıyla $A$'ya bir sıfır satır eklenir. Çözüm değişmez. Bu ayrıntı birim testte (`test_dlt_minimal_4_points`) kontrol edilir.

### 1.4 Hartley normalizasyonu

Piksel koordinatları (~0–1000) ile 1 aynı satırda yer aldığında $A$'nın sütunları çok farklı büyüklüklerde olur. Matris kötü koşullanır ve gürültü büyür. Hartley (1997) önerisiyle DLT'den önce her iki nokta kümesi ayrı ayrı normalize edilir:

1. Ağırlık merkezi $\mathbf{c}$ orijine taşınır.
2. Orijine ortalama uzaklık $\sqrt{2}$ olacak şekilde ölçeklenir: $s = \sqrt{2} \,/\, \frac{1}{N}\sum_i \|\mathbf{x}_i - \mathbf{c}\|$.

$$T = \begin{bmatrix} s & 0 & -s\,c_x \\ 0 & s & -s\,c_y \\ 0 & 0 & 1 \end{bmatrix}, \qquad
\hat{\mathbf{x}} = T\mathbf{x}, \quad \hat{\mathbf{x}}' = T'\mathbf{x}'$$

DLT normalize noktalarda $\hat H$'yi bulur, sonra normalizasyon geri alınır:

$$H = T'^{-1}\, \hat{H}\, T$$

### 1.5 Simetrik transfer hatası

Bir eşleşmenin $H$ ile ne kadar uyumlu olduğu iki yönde ölçülür:

$$e_i = \underbrace{\| \mathbf{x}'_i - H\mathbf{x}_i \|}_{\text{ileri}} + \underbrace{\| \mathbf{x}_i - H^{-1}\mathbf{x}'_i \|}_{\text{geri}}$$

(Her terimde homojen koordinat, son bileşenine bölünerek kartezyene çevrilir.) Yalnızca ileri hata kullanılsaydı, bir görüntüyü "sıkıştıran" kötü bir $H$ hatayı yapay olarak küçültebilirdi. İki yönlü hata bunu engeller. $e_i < \tau$ olan eşleşmeler **inlier** sayılır (bizde $\tau = 4$ px).

> Not: OpenCV yalnızca ileri hatayı kullanır ($\|\mathbf{x}' - H\mathbf{x}\| < \tau$). Aynı $\tau$ değerinde bizim ölçütümüz daha sıkıdır, çünkü iki hatanın toplamı eşiği geçmemelidir.

### 1.6 RANSAC

```
en_iyi = boş
N = max_iters
tekrarla (it < N):
    rastgele 4 eşleşme seç  (3'ü doğrusal ya da tekrar eden ise atla)
    DLT ile H hesapla
    tüm eşleşmelerde simetrik hata e_i -> inlier = {i : e_i < τ}
    daha çok inlier varsa (eşitlikte ortalama hata düşükse): en_iyi = bu model
        w = |inlier| / n ;   N = log(1-p) / log(1-w^4)
en iyi modelin tüm inlier'larıyla DLT -> H; inlier'ları bir kez güncelle, tekrar DLT
```

**İterasyon sayısı.** $w$ inlier oranı olsun. Rastgele 4'lü bir örneğin tamamen inlier olma olasılığı $w^4$'tür. $N$ denemenin hiçbirinin temiz olmama olasılığı $(1 - w^4)^N$'dir. Bunun $1 - p$'den küçük olmasını istersek:

$$(1 - w^4)^N \le 1 - p \quad\Longrightarrow\quad N = \left\lceil \frac{\log(1 - p)}{\log(1 - w^4)} \right\rceil$$

$w$ bilinmediğinden, her yeni en iyi modelde $w = |\text{inlier}| / n$ ile $N$ güncellenir (uyarlamalı RANSAC). $p = 0.995$ için:

| Inlier oranı $w$ | Outlier oranı | Gerekli $N$ |
|---|---|---|
| 0.5 | %50 | 83 |
| 0.3 | %70 | 652 |
| 0.2 | %80 | 3 309 |
| 0.1 | %90 | 52 981 |

Üst sınır `max_iters = 5000` olduğundan %90 outlier'da yeterli sayıda deneme yapılamaz. Deneylerde bu oranda başarının düşmesinin ana nedeni budur.

**Vektörizasyon.** Algoritma aynıdır, yalnızca hipotezler tek tek değil **200'lük gruplar** halinde üretilir. 200 örnek (200×4×2) tek seferde çekilir, 200 DLT problemi toplu SVD ile (200×9×9) çözülür ve 200×n'lik hata matrisi tek bir matris çarpımıyla hesaplanır. Python döngüsü yerine numpy'nin C kodu çalıştığı için ~6–8 kat hızlanma elde edilir (bkz. Tablo 3).

### 1.7 LO-RANSAC (lokal optimizasyon)

Gürültülü 4 noktadan bulunan model "yaklaşık doğru"dur ama gerçek inlier'ların bir kısmını kaçırır. Bu durumda $w$ olduğundan düşük tahmin edilir ve sonuç modeli de daha az doğru olur. LO-RANSAC (Chum, Matas & Kittler 2003; Lebeda vd. 2012) **yeni bir en iyi model bulunduğunda** şu adımı ekler:

1. **İç RANSAC:** Mevcut inlier kümesi $I$'dan minimal olmayan örnekler çekilir ($\min(12, |I|/2)$ nokta, 10 deneme; ilk deneme $I$'nın tamamı).
2. **İteratif en küçük kareler:** Her örnekten DLT ile bir $H$ bulunur. Eşik $3\tau \to \tau$ arasında 4 adımda düşürülür. Her adımda inlier'lar yeniden seçilir ve $H$ hepsiyle tekrar kestirilir.
3. $\tau$ eşiğinde en çok inlier toplayan model, mevcut en iyiden iyiyse onun yerine geçer.

LO adımı yalnızca yeni en iyi model bulunduğunda çalışır (toplamda log ölçeğinde birkaç kez), bu yüzden ek maliyeti küçüktür. İnlier sayısı arttığı için $N$ daha erken düşer ve çoğu durumda toplam süre kısalır. Kodda `ransac_homography(..., local_opt=True)` ile açılır.

### 1.8 Değerlendirme metriği: köşe hatası

Kestirilen $\hat H$ ile gerçek $H_{gt}$ karşılaştırılırken görüntünün dört köşesi $\mathbf{c}_k$ her iki matrisle taşınır ve ortalama uzaklık alınır (HPatches / DeTone vd. 2016'daki "mean corner error"):

$$E_{\text{köşe}} = \frac{1}{4}\sum_{k=1}^{4} \left\| \hat H \mathbf{c}_k - H_{gt}\,\mathbf{c}_k \right\|$$

Bu metrik $H$'nin elemanlarını doğrudan karşılaştırmaktan anlamlıdır, çünkü sonucu piksel cinsinden verir ve panoramadaki hizalama hatasıyla doğrudan ilişkilidir. **Başarı:** $E_{\text{köşe}} < 5$ px.

## 2. Deney düzeni

`experiments/robustness.py`:

1. Görüntüye köşeleri boyutun ±%15'i kadar rastgele oynatılmış bir **gerçek homografi** $H_{gt}$ uygulanır.
2. Orijinal ve bükülmüş görüntü arasında gerçek SIFT eşleşmeleri bulunur. $H_{gt}$'ye göre hatası < 1.5 px olanlar "temiz" küme olur.
3. Her denemede 300 eşleşme seçilir, hepsine $\mathcal{N}(0, \sigma^2)$ gürültü eklenir ve belirli bir oranı görüntüde rastgele noktalarla değiştirilir (outlier).
4. Dört yöntem aynı veride çalıştırılır: **Bizim RANSAC**, **Bizim LO-RANSAC**, **OpenCV RANSAC** (`cv2.RANSAC`), **MAGSAC++** (`cv2.USAC_MAGSAC`). Hepsinde eşik 4 px.

Her nokta 20 sahnenin ortalamasıdır (seed = 42). Medyan köşe hatası yalnızca sonlu değerler üzerinden hesaplanır. Başarı %50'nin altına düşünce medyan da başarısız tahminleri yansıtır (ör. %90 outlier'daki ~534 px).

Çalıştırma: `python experiments/robustness.py --trials 20 --out results/sentetik`

## 3. Sonuçlar — sentetik görüntü

![Outlier deneyi](../results/sentetik/outlier_sweep.png)
![Gürültü deneyi](../results/sentetik/noise_sweep.png)

*(Grafikler `results/` altındadır ve git'e girmez; rapora eklerken kopyalayın.)*

**Tablo 1a — Başarı oranı (%) — outlier oranına göre (σ = 1 px)**

| Outlier (%) | Bizim RANSAC | Bizim LO-RANSAC | OpenCV RANSAC | MAGSAC |
|---|---|---|---|---|
| 10 | 100.0 | 100.0 | 100.0 | 100.0 |
| 30 | 100.0 | 100.0 | 100.0 | 100.0 |
| 50 | 100.0 | 100.0 | 100.0 | 100.0 |
| 60 | 100.0 | 100.0 | 100.0 | 100.0 |
| 70 | 100.0 | 100.0 | 100.0 | 100.0 |
| 80 | 70.0 | **100.0** | 100.0 | 100.0 |
| 90 | 15.0 | 30.0 | 45.0 | 20.0 |

**Tablo 1b — Medyan köşe hatası (px)**

| Outlier (%) | Bizim RANSAC | Bizim LO-RANSAC | OpenCV RANSAC | MAGSAC |
|---|---|---|---|---|
| 10 | 0.81 | 0.62 | 0.69 | 0.46 |
| 30 | 0.80 | 0.47 | 0.53 | 0.47 |
| 50 | 1.03 | 0.77 | 0.58 | 0.63 |
| 60 | 1.27 | 0.83 | 0.81 | 0.71 |
| 70 | 1.50 | 0.98 | 0.81 | 0.80 |
| 80 | 2.53 | 0.93 | 1.20 | 0.98 |
| 90 | 534.33 | 534.33 | 5.87 | 557.84 |

**Tablo 1c — Ortalama süre (ms)**

| Outlier (%) | Bizim RANSAC | Bizim LO-RANSAC | OpenCV RANSAC | MAGSAC |
|---|---|---|---|---|
| 10 | 8.6 | 24.2 | 0.5 | 0.4 |
| 30 | 8.4 | 22.8 | 0.8 | 0.3 |
| 50 | 24.4 | 22.5 | 2.3 | 0.4 |
| 60 | 52.5 | 32.5 | 5.0 | 0.4 |
| 70 | 146.5 | 64.5 | 16.0 | 0.4 |
| 80 | 168.3 | 180.4 | 36.9 | 0.6 |
| 90 | 169.6 | 170.9 | 37.4 | 0.6 |

**Tablo 2a — Başarı oranı (%) — gürültüye göre (outlier %30)**

| σ (px) | Bizim RANSAC | Bizim LO-RANSAC | OpenCV RANSAC | MAGSAC |
|---|---|---|---|---|
| 0 | 100.0 | 100.0 | 100.0 | 100.0 |
| 0.5 | 100.0 | 100.0 | 100.0 | 100.0 |
| 1 | 100.0 | 100.0 | 100.0 | 100.0 |
| 2 | 90.0 | 100.0 | 90.0 | 100.0 |
| 3 | 35.0 | 80.0 | 65.0 | 95.0 |
| 5 | 0.0 | 0.0 | 5.0 | 50.0 |

**Tablo 2b — Medyan köşe hatası (px)**

| σ (px) | Bizim RANSAC | Bizim LO-RANSAC | OpenCV RANSAC | MAGSAC |
|---|---|---|---|---|
| 0 | 0.18 | 0.18 | 0.18 | 0.19 |
| 0.5 | 0.31 | 0.31 | 0.31 | 0.32 |
| 1 | 0.74 | 0.53 | 0.59 | 0.37 |
| 2 | 3.35 | 2.09 | 2.41 | 1.04 |
| 3 | 5.79 | 3.12 | 3.75 | 1.23 |
| 5 | 14.39 | 10.79 | 8.46 | 4.90 |

**Tablo 3 — Vektörizasyon ve LO'nun etkisi** (aynı veri: 10 sahne × 3 tekrar = 30 deneme, σ = 1 px)

| Outlier (%) | Döngülü RANSAC (eski) | Vektörize RANSAC | Vektörize + LO |
|---|---|---|---|
| 50 | 100% / 141 ms | 100% / 24 ms | 100% / 21 ms |
| 70 | 100% / 1008 ms | 100% / 128 ms | 100% / 59 ms |
| 80 | 83% / 1256 ms | 67% / 162 ms | **100%** / 172 ms |
| 90 | 3% / 1259 ms | 7% / 163 ms | 10% / 165 ms |

*Döngülü ve vektörize RANSAC aynı algoritmadır; başarı farkları yalnızca rastgele örneklemeden kaynaklanır (%80'de iki sürüm de 67–83% bandında).*

### 3.1 Yorum

- **%70 outlier'a kadar** dört yöntem de %100 başarılıdır. Bizim RANSAC'ın köşe hatası 0.8–1.5 px ile biraz daha yüksektir. LO adımı bunu OpenCV ile aynı düzeye (0.5–1.0 px) indirir.
- **%80 outlier'da** düz RANSAC'ın başarısı %70'e düşer, LO-RANSAC %100'e çıkar. Nedeni: gürültülü 4 noktalı model gerçek inlier'ların bir kısmını kaçırır, $w$ olduğundan düşük kalır ve seçilen model daha az doğru olur. LO, en iyi modeli tüm inlier'larla düzelterek bu sorunu giderir.
- **%90 outlier'da** tüm yöntemler zorlanır. Bizim için temel sınır `max_iters = 5000`'dir; gerekli $N \approx 53\,000$'dir (bkz. 1.6). Ayrıca 300 eşleşmede yalnızca 30 inlier kalır ve rastgele outlier'lardan oluşan sahte kümeler de rekabet eder.
- **Gürültüde** MAGSAC++ açık ara en dayanıklıdır (σ = 3 px'te %95, σ = 5 px'te %50). MAGSAC tek bir sabit eşik yerine eşiği bir aralıkta marjinalleştirir; bu yüzden eşik seçimine duyarlı değildir. LO-RANSAC, σ = 3'te başarıyı %35'ten %80'e çıkararak OpenCV RANSAC'ı (%65) geçer. Simetrik hatanın sıkılığı, yüksek gürültüde düz RANSAC'ın neden daha çabuk düştüğünü de açıklar.
- **Hız:** Vektörizasyon RANSAC'ı ~6–8 kat hızlandırdı (%70'te 1008 → 128 ms). LO düşük-orta outlier oranlarında ~15 ms sabit ek yük getirir, %60–70'te ise $N$'yi düşürerek toplam süreyi yarıya indirir. OpenCV'nin C++ uygulamaları hâlâ 5–300 kat hızlıdır. Bu beklenen bir sonuçtur, çünkü bizim uygulamamızın amacı yöntemi şeffaf biçimde göstermektir.

## 4. Sonuçlar — gerçek fotoğraflar

*Fotoğraflar `data/set1..3` klasörlerine eklenince doldurulacak:*

```
python experiments/robustness.py --image data/set1/01.jpg --trials 20 --out results/set1
python experiments/robustness.py --image data/set2/01.jpg --trials 20 --out results/set2
python experiments/robustness.py --image data/set3/01.jpg --trials 20 --out results/set3
```

Her komut `results/setX/tablolar.md` dosyasına yukarıdaki biçimde tablolar yazar.

| Set | Sahne | %80 outlier başarı (RANSAC / LO / OpenCV / MAGSAC) | σ = 3 px başarı | Not |
|---|---|---|---|---|
| set1 | Dış mekan | – | – | – |
| set2 | İç mekan | – | – | – |
| set3 | Tekrar eden doku / az detay | – | – | – |

### 4.1 Ardışık fotoğraf çiftleri (pairwise demo)

`python experiments/pairwise_demo.py data/setX/01.jpg data/setX/02.jpg`

| Set | Eşleşme | Inlier (bizim) | Inlier oranı | Overlay yorumu |
|---|---|---|---|---|
| set1 | – | – | – | – |
| set2 | – | – | – | – |
| set3 | – | – | – | – |

## Kaynaklar

- R. Hartley, "In defense of the eight-point algorithm", *IEEE TPAMI*, 1997.
- R. Hartley, A. Zisserman, *Multiple View Geometry in Computer Vision*, 2. baskı, 2004 (Bölüm 4: DLT, normalizasyon, RANSAC).
- M. A. Fischler, R. C. Bolles, "Random Sample Consensus", *Comm. ACM*, 1981.
- O. Chum, J. Matas, J. Kittler, "Locally Optimized RANSAC", *DAGM*, 2003.
- K. Lebeda, J. Matas, O. Chum, "Fixing the Locally Optimized RANSAC", *BMVC*, 2012.
- D. Barath, J. Noskova, M. Ivashechkin, J. Matas, "MAGSAC++", *CVPR*, 2020.
- D. G. Lowe, "Distinctive Image Features from Scale-Invariant Keypoints", *IJCV*, 2004.
- V. Balntas vd., "HPatches", *CVPR*, 2017.
