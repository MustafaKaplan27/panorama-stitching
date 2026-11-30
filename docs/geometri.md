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

![Outlier deneyi — sentetik](img/sentetik_outlier_sweep.png)
![Gürültü deneyi — sentetik](img/sentetik_noise_sweep.png)

*(Rapordaki görseller `docs/img/` altında git'e eklidir. `results/` ise her çalıştırmada yeniden üretilir ve git'e girmez.)*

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

### 4.1 Veri: set1 (dış mekan, kampüs)

6 fotoğraf, 1500×2000 dikey, elde tutularak çekildi. İşlemede uzun kenar 1200 px'e küçültüldü. Fotoğraflar sağdan sola çekildiği için soldan sağa olacak şekilde `01.jpg … 06.jpg` olarak yeniden adlandırıldı.

![set1 fotoğrafları (soldan sağa)](img/set1_fotograflar.jpg)

### 4.2 Ardışık fotoğraf çiftleri (pairwise demo)

`python experiments/pairwise_demo.py data/set1/0i.jpg data/set1/0j.jpg --out results/pairs/0i_0j`

**Tablo 4 — İnlier sayıları** (eşik 4 px; bizim yöntem simetrik hata, OpenCV/MAGSAC ileri hata kullanır)

| Çift | Eşleşme | Bizim RANSAC | Bizim (τ = 8 px, LO) | OpenCV RANSAC | MAGSAC |
|---|---|---|---|---|---|
| 01–02 | 984 | 634 (%64) | 896 | 902 (%92) | 912 (%93) |
| 02–03 | 651 | 473 (%73) | 571 | 564 (%87) | 572 (%88) |
| 03–04 | 657 | 377 (%57) | 576 | 570 (%87) | 577 (%88) |
| 04–05 | 668 | 400 (%60) | 583 | 545 (%82) | 580 (%87) |
| 05–06 | 807 | 478 (%59) | 563 | 549 (%68) | 555 (%69) |

**İnlier farkı neden var?** İlk bakışta bizim RANSAC'ın %20–30 daha az inlier bulması bir hata gibi görünebilir. Ancak OpenCV'nin bulduğu $H$ bizim ölçütümüzle (simetrik hata < 4 px) değerlendirildiğinde, o da yalnızca 340–700 inlier verir; bu bizim sayılarımızla aynı düzeydedir. Simetrik hata, yaklaşık olarak ileri hatanın iki katıdır. Bu nedenle bizim yöntemde $\tau = 8$ px, OpenCV'deki $\tau = 4$ px'e karşılık gelir ve bu eşikle inlier sayıları OpenCV ile neredeyse aynı çıkar (Tablo 4, 4. sütun). Yani fark algoritmadan değil, hata tanımından kaynaklanır.

**Overlay yorumu.** Beş çiftin hepsinde örtüşme bölgesinde bina kenarları, trafik levhaları, park halindeki arabalar ve parke deseni çift görünmeden üst üste oturuyor. Kalan tek "hayalet" görüntüler yürüyen yayalar ve rüzgârda sallanan ağaçtır. Bunlar sahnedeki hareketten kaynaklanır, geometrik hata değildir; çözümü blending aşamasındadır (dikiş seçimi / multi-band). Inlier'ların çoğu ön plandaki parke zeminde toplanır, çünkü SIFT noktalarının çoğu orada. Ufuktaki binaların da hizalı olması, belirgin bir paralaks olmadığını gösterir.

![01–02 eşleşmeleri — bizim RANSAC (yeşil: inlier, kırmızı: outlier)](img/set1_01_02_matches_ours.jpg)
![01–02 eşleşmeleri — OpenCV RANSAC](img/set1_01_02_matches_opencv.jpg)
![01–02 hizalama kontrolü (LO-RANSAC, yarı saydam bindirme)](img/set1_01_02_overlay_ours_lo.jpg)
![03–04 hizalama kontrolü (bizim RANSAC)](img/set1_03_04_overlay_ours.jpg)

### 4.3 Dayanıklılık deneyi (set1/01.jpg)

`python experiments/robustness.py --image data/set1/01.jpg --trials 20 --out results/set1`

Düzen 2. bölümdeki ile aynıdır, yalnızca sentetik görüntü yerine gerçek fotoğraf kullanılır. Tam tablolar: `results/set1/tablolar.md`.

![Outlier deneyi — set1](img/set1_outlier_sweep.png)
![Gürültü deneyi — set1](img/set1_noise_sweep.png)

**Tablo 5a — Outlier oranına göre başarı (%) / medyan köşe hatası (px)** (σ = 1 px)

| Outlier (%) | Bizim RANSAC | Bizim LO-RANSAC | OpenCV RANSAC | MAGSAC |
|---|---|---|---|---|
| 10 | 100 / 1.11 | 100 / 0.87 | 100 / 0.99 | 100 / 0.56 |
| 30 | 100 / 1.35 | 100 / 0.96 | 100 / 1.02 | 100 / 0.72 |
| 50 | 100 / 1.26 | 100 / 1.18 | 100 / 0.86 | 100 / 0.74 |
| 60 | 90 / 1.49 | 100 / 1.07 | 100 / 1.01 | 100 / 1.00 |
| 70 | 100 / 2.04 | 100 / 1.23 | 100 / 1.09 | 100 / 0.94 |
| 80 | 65 / 3.93 | **100** / 1.55 | 100 / 1.51 | 95 / 1.32 |
| 90 | 10 / – | 15 / – | 30 / 9.30 | 15 / – |

**Tablo 5b — Gürültüye göre başarı (%) / medyan köşe hatası (px)** (outlier %30)

| σ (px) | Bizim RANSAC | Bizim LO-RANSAC | OpenCV RANSAC | MAGSAC |
|---|---|---|---|---|
| 0 | 100 / 0.21 | 100 / 0.21 | 100 / 0.21 | 100 / 0.21 |
| 0.5 | 100 / 0.35 | 100 / 0.35 | 100 / 0.35 | 100 / 0.36 |
| 1 | 100 / 1.08 | 100 / 0.75 | 100 / 0.93 | 100 / 0.61 |
| 2 | 55 / 4.51 | **100** / 2.10 | 75 / 4.31 | 100 / 1.49 |
| 3 | 30 / 7.89 | 55 / 4.86 | 30 / 6.62 | 100 / 1.92 |
| 5 | 0 / 16.67 | 5 / 16.16 | 0 / 16.76 | 45 / 5.74 |

**Tablo 5c — Ortalama süre (ms)**

| Outlier (%) | Bizim RANSAC | Bizim LO-RANSAC | OpenCV RANSAC | MAGSAC |
|---|---|---|---|---|
| 50 | 23.3 | 22.7 | 2.2 | 0.4 |
| 70 | 136.9 | 63.9 | 14.5 | 0.5 |
| 80 | 193.6 | 207.7 | 38.2 | 0.7 |

*(%90'da başarı %50'nin altında olduğu için medyan hata başarısız tahminleri yansıtır ve "–" ile gösterildi.)*

**Yorum.** Gerçek fotoğrafta sonuçlar sentetik deneyle aynı eğilimi gösteriyor. Gerçek doku daha fazla tekrar eden desen (parke) içerdiği için hatalar biraz daha yüksek:
- %80 outlier'da LO-RANSAC, düz RANSAC'ın başarısını %65'ten %100'e çıkarıyor ve OpenCV RANSAC'la aynı düzeye geliyor.
- σ = 2 px gürültüde LO-RANSAC %100 başarıyla OpenCV RANSAC'ı (%75) geçiyor; yalnızca MAGSAC++ eşit.
- σ ≥ 3 px'te MAGSAC++ açık ara en iyisi: eşiği marjinalleştirdiği için sabit eşikli yöntemlerin düştüğü yerde çalışmaya devam ediyor.

### 4.4 Yeniden izdüşüm (reprojection) hatası — gerçek çiftler

`python experiments/reprojection.py data/set1 --out results/set1`

Gerçek fotoğraflarda $H_{gt}$ bilinmediği için köşe hatası hesaplanamaz. Bunun yerine ileri yönlü yeniden izdüşüm hatası kullanılır:

$$e_i = \| \mathbf{x}'_i - H\mathbf{x}_i \|, \qquad \text{RMSE} = \sqrt{\tfrac{1}{|S|}\textstyle\sum_{i \in S} e_i^2}$$

Her çiftte eşleşmeler bir kez bulunur ve dört yöntem aynı eşleşmeleri kullanır (eşik 4 px).

**Tablo 6a — Kendi inlier'ları üzerinde: inlier sayısı / RMSE (px)**

| Çift | Eşleşme | Bizim RANSAC | Bizim LO-RANSAC | OpenCV RANSAC | MAGSAC |
|---|---|---|---|---|---|
| 01-02 | 984 | 649 / 0.89 | 686 / 1.08 | 902 / 1.69 | 912 / 1.76 |
| 02-03 | 651 | 462 / 0.95 | 472 / 0.98 | 564 / 1.40 | 572 / 1.48 |
| 03-04 | 657 | 395 / 1.11 | 414 / 1.09 | 570 / 1.87 | 577 / 1.89 |
| 04-05 | 668 | 428 / 1.02 | 419 / 0.99 | 545 / 2.06 | 580 / 2.00 |
| 05-06 | 807 | 477 / 0.93 | 472 / 0.90 | 549 / 1.42 | 555 / 1.47 |

**Tablo 6b — Tüm yöntemlerin ortak inlier'ları üzerinde RMSE (px)**

| Çift | Ortak inlier | Bizim RANSAC | Bizim LO-RANSAC | OpenCV RANSAC | MAGSAC |
|---|---|---|---|---|---|
| 01-02 | 554 | 0.830 | 1.026 | 1.148 | 1.276 |
| 02-03 | 456 | 0.931 | 0.930 | 0.950 | 1.064 |
| 03-04 | 354 | 1.016 | 1.003 | 1.403 | 1.334 |
| 04-05 | 353 | 0.944 | 0.935 | 1.980 | 1.764 |
| 05-06 | 466 | 0.902 | 0.889 | 0.963 | 1.079 |

**Yorum.** Tüm yöntemler tüm çiftlerde yaklaşık 1–2 px RMSE ile hizalıyor. 1200 px'lik görüntüde bu, gözle fark edilmeyecek düzeydedir ve overlay'lerdeki temiz görünümle uyumludur.

Tablo 6a'daki fark büyük ölçüde eşik tanımından gelir. OpenCV/MAGSAC daha gevşek ölçütle daha çok ve daha uzak noktaları kabul eder; bu da RMSE'yi yükseltir. Tablo 6b aynı nokta kümesinde karşılaştırır, fakat dikkatli okunmalıdır:
- Ortak küme pratikte en sıkı yöntemin (bizim simetrik eşiğimiz) inlier kümesine çok yakındır.
- Bizim $H$ tam da bu noktalara en küçük karelerle oturtulmuştur.
- Dolayısıyla bu tablo bizim lehimize hafif yanlıdır.

Doğru sonuç şudur: hiçbir yöntem diğerinden belirgin biçimde kötü hizalamıyor. Tek dikkat çeken nokta 04–05 çiftindeki OpenCV RANSAC'ın görece yüksek hatasıdır (~2 px).

### 4.5 Diğer setler

set2 (iç mekan) ve set3 (tekrar eden doku / az detay) fotoğrafları eklenince aynı komutlarla doldurulacak.

## 5. Geliştirme süreci ve başarısız denemeler

Bu bölüm geliştirme sırasında karşılaşılan hataları ve yanlış yorumlanabilecek ara sonuçları belgeler. İlgili commit'ler git geçmişinde görülebilir (`git log`).

### 5.1 Başlangıç: döngülü RANSAC çok yavaştı (commit `76e86e1`)

İlk RANSAC her hipotezi bir Python döngüsünde tek tek üretip değerlendiriyordu. Doğruydu (birim testleri geçti), ancak %70 outlier'da tek bir homografi ~1 sn sürüyordu. Bunun nedeni, $N$'nin $w$ düştükçe hızla artmasıdır (bkz. 1.6'daki tablo: %70'te 652, %80'de 3 309 iterasyon). 6 fotoğraflık bir panorama ve 20×7 sahnelik deneyler için bu süre fazlaydı.

### 5.2 Başarısız deneme: vektörize DLT'de kaybolan çözüm (commit `8d8a59d`)

**Ne yaptık:** DLT'yi toplu (K×4×2) çalışacak şekilde yeniden yazdık. Çok noktalı durumda dev $U$ matrisini (2N×2N) hesaplamamak için `np.linalg.svd(A, full_matrices=False)` kullandık.

**Ne oldu:** Eski ve yeni sürümü aynı veride karşılaştıran ölçüm betiğinde yeni sürümün başarısı çöktü:

| Outlier (%) | Döngülü (eski) | İlk vektörize deneme | İlk deneme + LO |
|---|---|---|---|
| 50 | 100% | **3.3%** | 76.7% |
| 70 | 100% | **0%** | 16.7% |
| 80 | 83.3% | **0%** | 0% |

Var olan birim testlerinden biri (`test_ransac_with_outliers`) de kırıldı.

**Neden:** 4 noktada $A$ matrisi 8×9 boyutundadır. `full_matrices=False` ile SVD yalnızca $\min(8, 9) = 8$ sağ tekil vektör döndürür. Aradığımız çözüm, $A$'nın sıfır uzayındaki **9. vektördür** ve bu vektör hiç hesaplanmıyordu. Kod hata vermeden anlamsız bir $H$ üretiyordu. Bunu, aynı 4 nokta için bilinen bir $H$ ile toplu ve tekli DLT sonuçlarını karşılaştırarak bulduk.

**Düzeltme:** 4 noktada $A$'ya bir sıfır satır eklenerek 9×9 yapılır (çözüm değişmez). Ardından vektörize sürüm eskisiyle aynı başarıyı ~6–8 kat hızlı verdi (Tablo 3).

**Ders:** Mevcut DLT testi 50 noktayla çalışıyordu, bu yüzden 8×9 durumunu hiç denemiyordu. RANSAC'ın asıl kullandığı minimal durum (4 nokta) test edilmiyordu. İki yeni test eklendi: `test_dlt_minimal_4_points` ve `test_dlt_batch_matches_single`.

### 5.3 Yanıltıcı ara sonuç: "bizim RANSAC %30 daha az inlier buluyor"

İlk gerçek fotoğraf denemesinde (set1, pairwise demo) bizim RANSAC her çiftte OpenCV'den %20–30 daha az inlier buldu (ör. 01–02: 634'e karşı 902). İlk akla gelen yorum "bizim uygulamada hata var" idi.

**İnceleme:**
- OpenCV'nin bulduğu $H$ bizim ölçütümüzle (simetrik hata < 4 px) değerlendirildiğinde, o da yalnızca 340–700 inlier verdi.
- Bizim eşiği 8 px yapınca inlier sayıları OpenCV ile neredeyse aynı çıktı (Tablo 4).

**Sonuç:** Algoritmada hata yok. Simetrik hata yaklaşık iki kat büyük olduğu için aynı sayısal eşik bizde daha sıkı bir ölçüttür (bkz. 1.5). Bu yüzden yöntemleri inlier sayısıyla değil, köşe hatası (sentetik) ve aynı nokta kümesindeki yeniden izdüşüm hatası (gerçek) ile karşılaştırıyoruz.

### 5.4 Hatalı test tasarımı (commit `7338149`)

`backend="ours_lo"` için yazdığımız ilk test, $H$'nin elemanlarını sabit bir toleransla (`atol=0.05`) karşılaştırıyordu ve başarısız oldu. Sorun kodda değil testteydi: $H$'nin elemanları çok farklı ölçeklerde ($h_{13} \approx 30$ px öteleme, $h_{31} \approx 10^{-4}$). Bu yüzden eleman bazlı tek bir tolerans anlamsızdır. Test, diğer testlerde olduğu gibi piksel cinsinden köşe hatasıyla yeniden yazıldı.

### 5.5 Bilinen sınırlama: %90 outlier

%90 outlier'da gerekli iterasyon sayısı ~53 000'dir, ama `max_iters = 5000` ile sınırlıyız. Bu nedenle başarı %10–30'da kalıyor. Üst sınırı artırmak süreyi ~10 kat uzatır. Gerçek fotoğraf çiftlerimizde outlier oranı yaklaşık %7–32 aralığında olduğu için (Tablo 4, OpenCV/MAGSAC inlier oranları) bu sınır pratikte sorun oluşturmuyor ve değiştirilmedi.

## Kaynaklar

- R. Hartley, "In defense of the eight-point algorithm", *IEEE TPAMI*, 1997.
- R. Hartley, A. Zisserman, *Multiple View Geometry in Computer Vision*, 2. baskı, 2004 (Bölüm 4: DLT, normalizasyon, RANSAC).
- M. A. Fischler, R. C. Bolles, "Random Sample Consensus", *Comm. ACM*, 1981.
- O. Chum, J. Matas, J. Kittler, "Locally Optimized RANSAC", *DAGM*, 2003.
- K. Lebeda, J. Matas, O. Chum, "Fixing the Locally Optimized RANSAC", *BMVC*, 2012.
- D. Barath, J. Noskova, M. Ivashechkin, J. Matas, "MAGSAC++", *CVPR*, 2020.
- D. G. Lowe, "Distinctive Image Features from Scale-Invariant Keypoints", *IJCV*, 2004.
- V. Balntas vd., "HPatches", *CVPR*, 2017.
