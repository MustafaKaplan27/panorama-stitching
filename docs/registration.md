# Kayıt (Registration) ve Warping

*Sorumlu: Kişi 2 (Zehra Işık). Kod: `registration.py`, `main.py` (seçenekler), `tests/test_registration.py`, `experiments/registration_experiments.py`*

Bu modül, Kişi 1'in ikili homografilerini (`estimate_homography`) alır, tüm görüntüleri tek bir referans görüntüye bağlar ve hepsini ortak bir canvas'a büker. Çıktı (canvas boyutunda görüntüler + bool maskeler) Kişi 3'ün `blend()` fonksiyonuna gider.

Çekirdek adımların hepsi sıfırdan yazıldı: zincirleme, canvas hesabı, ters eşleme, bilinear interpolasyon, silindirik izdüşüm ve odak uzaklığı kestirimi. `cv2.warpPerspective` yalnızca test ve deneylerde karşılaştırma için kullanıldı.

## 1. Yöntem

### 1.1 Homografileri referansa zincirleme

Ekip konvansiyonu $\mathbf{x}_{dst} \sim H\,\mathbf{x}_{src}$. Komşu çiftler için $H_{k \to k+1}$ hesaplanır ($img_{k+1} \sim H_{k\to k+1}\, img_k$). Referans $r$ için her görüntünün homografisi $H_i$ ($ref \sim H_i\, img_i$):

$$
H_i =
\begin{cases}
H_{r-1\to r}\cdots H_{i+1\to i+2}\,H_{i\to i+1} & i < r \\
I & i = r \\
H_{r\to r+1}^{-1}\cdots H_{i-1\to i}^{-1} & i > r
\end{cases}
$$

Her çarpımdan sonra $H_{33}=1$ yapılır (ölçek serbest olduğu için).

**Referans seçimi:** Varsayılan referans orta görüntüdür ($r = \lfloor (N-1)/2 \rfloor$). Uçlardaki perspektif gerilmesi ve zincirde biriken hata iki yana eşit dağılır, en uzun zincir yarıya iner. Deney 3 bunu gösteriyor.

### 1.2 Canvas

Her görüntünün 4 köşesi $H_i$ ile referans düzlemine taşınır. Köşelerin min/max değerleri canvas sınırlarını verir. Negatif koordinatlar için bir öteleme eklenir:

$$T = \begin{bmatrix}1&0&-x_{min}\\0&1&-y_{min}\\0&0&1\end{bmatrix}, \qquad \text{canvas pikseli} \sim T\,H_i\,\mathbf{x}$$

Bir köşenin homojen paydası $w \le 0$ çıkarsa o nokta kameranın "arkasına" düşer: görüş açısı düzlemsel panorama için çok geniştir (~180°'ye yaklaşır). Bu durumda kod anlaşılır bir hata verir ve silindirik warp'ı önerir. Canvas aşırı büyükse (>60 MP) de aynı şekilde durur.

### 1.3 Ters eşleme (inverse mapping)

İleri eşlemede (kaynak → hedef) piksel konumları tam sayıya denk gelmez, hedefte delikler kalır. Bu yüzden ters yön kullanılır: canvas'taki **her** piksel $(u,v)$ için kaynaktaki karşılığı bulunur:

$$\begin{bmatrix}x\\y\\1\end{bmatrix} \sim (T H_i)^{-1}\begin{bmatrix}u\\v\\1\end{bmatrix}$$

Değer, kaynakta kesirli $(x, y)$ konumunda interpolasyonla okunur. Hız ve bellek için yalnızca görüntünün canvas'ta kapladığı dikdörtgen taranır, satır blokları (256 satır) halinde ve numpy ile vektörize işlenir.

### 1.4 Bilinear interpolasyon

$x_0=\lfloor x\rfloor,\ y_0=\lfloor y\rfloor,\ a=x-x_0,\ b=y-y_0$ için:

$$I(x,y) = (1-a)(1-b)\,I_{y_0,x_0} + a(1-b)\,I_{y_0,x_0+1} + (1-a)b\,I_{y_0+1,x_0} + ab\,I_{y_0+1,x_0+1}$$

Geçerli bölge $0 \le x \le w-1,\ 0 \le y \le h-1$; dışı maskede `False` ve siyah olur. Sağ ve alt kenarda $x_0$ en fazla $w-2$ alınır (o zaman $a=1$), böylece dizinin dışına taşılmaz. Karşılaştırma için en yakın komşu (`interp="nearest"`) da var.

### 1.5 Silindirik izdüşüm

Kamera yalnızca dikey eksen etrafında dönüyorsa, yarıçapı $f$ olan bir silindir üzerinde bu dönme **yatay bir kaymaya** dönüşür. Düzlemsel panoramadaki aşırı gerilme olmaz. Çıktı pikseli $(x_c, y_c)$ ve görüntü merkezi $(c_x, c_y)$ için (ters eşleme):

$$\theta = \frac{x_c - c'_x}{f},\quad h=\frac{y_c-c_y}{f},\qquad x = f\tan\theta + c_x,\quad y = \frac{f\,h}{\cos\theta}+c_y$$

İleri yön (noktalar için): $x_c = f\arctan\frac{x-c_x}{f}$, $y_c = \frac{f\,(y-c_y)}{\sqrt{(x-c_x)^2+f^2}}$.

Silindirik görüntülerin kendi maskeleri vardır (kenarlar eğri). Canvas'a bükerken maske de aynı interpolasyonla örneklenir ve yalnızca tamamen geçerli komşuluklar kabul edilir ($>0.999$). Böylece kenarlarda siyah sızma olmaz.

**Silindir üzerindeki model:** Silindirik görüntüler arasında tam homografi yerine **saf kayma** kullanılır. Kişi 1'in RANSAC inlier'larından $(t_x,t_y) = \mathrm{medyan}(\mathbf{x}_{dst}-\mathbf{x}_{src})$. Medyan, kalan aykırı değerlere dayanıklıdır. Tam H seçeneği (`cyl_model="homography"`) karşılaştırma için tutuldu (Deney 5).

### 1.6 Odak uzaklığı $f$ kestirimi

Görüntülerde EXIF bilgisi yok, bu yüzden $f$ veriden kestirilmeli. İki yöntem denendi:

1. **Szeliski formülü:** Yalnızca dönen kamerada $H = K R K^{-1}$, $K=\mathrm{diag}(f,f,1)$. $R$'nin satır ve sütunlarının dik ve birim olması $f$ için iki denklem verir. Bu formül, kamera aynı zamanda yer değiştirdiğinde bozuluyor (bkz. 3.1).
2. **Arama (kullanılan yöntem):** Doğru $f$'de, komşu görüntülerdeki eşleşmelerin silindir koordinatları yalnızca bir kaymayla farklı olmalı. Her aday $f$ için inlier noktalar silindire taşınır, çift başına medyan kayma çıkarılır, kalan uzaklıkların medyanı hata olarak alınır:

$$E(f) = \frac{1}{N-1}\sum_{k}\ \mathrm{medyan}_j\ \big\|\,\mathbf{d}_{kj}(f) - \mathrm{medyan}_j\,\mathbf{d}_{kj}(f)\big\|, \qquad \mathbf{d}_{kj} = \mathrm{cyl}_f(\mathbf{x}'_{kj}) - \mathrm{cyl}_f(\mathbf{x}_{kj})$$

Önce $[0.25, 4]\times$ uzun kenar aralığında logaritmik ızgara (40 değer), sonra en iyi değerin çevresinde 41 değerlik ince ızgara. Görüntülere dokunulmaz, yalnızca noktalar dönüştürüldüğü için çok hızlı. Sentetik testte (saf dönme, $f=700$, 0.5 px gürültü) gerçek değer %5'ten iyi bulunuyor (`test_estimate_focal_recovers_true_focal`).

### 1.7 Kullanım

```bash
python main.py data/set1 --warp cylindrical --backend ours_lo --blend multiband
python main.py data/set2 --warp plane --ref 2 --blend feather --gain
python main.py data/set1 --warp cylindrical --focal 800 --interp nearest
python experiments/registration_experiments.py          # tüm tablolar ve görseller
python -m pytest tests/test_registration.py -v           # 14 test
```

## 2. Deneyler

Tüm sayılar `experiments/registration_experiments.py` çıktısıdır. RANSAC backend'i `ours_lo`, görüntüler uzun kenar 1200 px olacak şekilde küçültülmüş.

### Deney 1 — İnterpolasyon (set1, 01 → 02 düzlemi)

| Yöntem | Süre (s) | cv2 ile ort. mutlak fark | İleri-geri PSNR (dB) |
|---|---|---|---|
| Bizim bilinear | 0.23 | 0.00 | 35.04 |
| Bizim en yakın komşu | 0.07 | 2.41 | 39.42 |
| cv2.warpPerspective (INTER_LINEAR) | 0.010 | 0 | — |

- Bizim bilinear warp, OpenCV'nin sonucuyla geçerli bölgede **aynı** (ortalama fark 0.00 gri seviye). Bu, ters eşleme ve interpolasyon formülünün doğru olduğunu gösteriyor. OpenCV ~20 kat hızlı (C++ ve SIMD), bizimki numpy.
- İleri-geri testinde (bük, sonra $H^{-1}$ ile geri bük) en yakın komşu daha yüksek PSNR verdi. Sebebi şu: bu çiftte $H$ görüntüyü büyütüyor (~1.4×). Büyütmede en yakın komşu pikselleri kopyalıyor, geri dönüşte çoğu aynı piksele denk geliyor. Bilinear ise iki kez yumuşatıyor. Yani bu metrik büyütme durumunda en yakın komşuyu kayırıyor. Görsel karşılaştırmada ise en yakın komşuda kenarlarda belirgin merdiven etkisi var (aşağıda: direkler ve tabela kenarı). Bu yüzden varsayılan bilinear.

![İnterpolasyon](img/reg_interp_zoom.jpg)

### Deney 2 — Odak uzaklığı

| Set | Szeliski formülü (px) | Arama yöntemi (px) | Artık hata (px) |
|---|---|---|---|
| set1 | 312 | 828 | 9.83 |
| set2 | 857 | 660 | 14.18 |

![Odak araması](img/reg_focal_search.png)

set1'de eğrinin belirgin bir minimumu var. set2'de eğri daha düz: 600–1000 px arası hata neredeyse aynı. Bu yüzden set2'de $f$ daha belirsiz, ama bu aralıktaki her değer makul bir panorama veriyor. Artık hatanın birkaç pikselde kalmaması, kameranın tam optik merkezi etrafında dönmemesinden (paralaks) kaynaklanıyor (bkz. 3.1).

### Deney 3 — Referans seçimi (düzlemsel warp)

| Set | Referans | Canvas (G × Y) | Canvas (MP) | En çok gerilen görüntü (alan oranı) |
|---|---|---|---|---|
| set1 | 0 / 2 / 5 | gösterilemez (köşe kameranın arkasında) | — | — |
| set2 | 0 | gösterilemez | — | — |
| set2 | **2 (orta)** | 2947 × 2575 | 7.6 | 3.4× |
| set2 | 4 | gösterilemez | — | — |

set2'de yalnızca **orta** referansla düzlemsel panorama mümkün. Uçtaki bir görüntü referans olunca karşı uçtaki görüntü düzlemin arkasına taşıyor. set1 (6 görüntü, geniş açı) hiçbir referansla düzleme sığmıyor. Bu, silindirik warp'ın gerekli olduğunu gösteriyor.

### Deney 4 — Zincir hatası (i → i+2)

Zincirlenmiş $H_{i+1\to i+2}H_{i\to i+1}$ ile doğrudan kestirilen $H_{i\to i+2}$'nin görüntü köşelerini taşıdığı yerler arasındaki ortalama fark:

| Set | Çift | Ort. köşe farkı (px) | Doğrudan inlier |
|---|---|---|---|
| set1 | 00 → 02 | 32.9 | 137 |
| set1 | 01 → 03 | 160.4 | 98 |
| set1 | 02 → 04 | 286.3 | 110 |
| set1 | 03 → 05 | 380.9 | 93 |
| set2 | 00 → 02 | 21.8 | 22 |
| set2 | 01 → 03 / 02 → 04 | doğrudan H bulunamadı (örtüşme yok) | 4 |

Farklar büyük, ama dikkatli yorumlanmalı:

1. Köşeler örtüşme bölgesinin dışında kalıyor. Homografinin uzak bölgelerde yaptığı küçük hata köşede büyüyor.
2. Doğrudan $i \to i+2$ eşleşmeleri az ve küçük bir bölgede (93–137 inlier). Bu yüzden "doğrudan" kestirim de kesin bir referans değil.
3. set1'de kamera yer değiştirmiş, eşleşmeler büyük ölçüde yakındaki yer döşemesinden geliyor (paralaks).

Yine de çıkarılacak ders net: zincir uzadıkça hata birikiyor. Orta referans seçmenin bir sebebi de bu: set1'de uçtaki referansla en uzun zincir 5 adım, orta referansla en fazla 3 adım. Global bir optimizasyon (bundle adjustment) bu projenin kapsamı dışında bırakıldı.

### Deney 5 — Warp modeli

| Set | Model | Canvas (G × Y) | Dolu oran | Süre (s) | f (px) |
|---|---|---|---|---|---|
| set1 | düzlemsel | başarısız (köşe kameranın arkasında) | — | — | — |
| set1 | silindirik + tam H | 2394 × 1254 | 0.85 | 9.5 | 831 |
| set1 | **silindirik + kayma** | 2426 × 1246 | **0.94** | 8.2 | 831 |
| set2 | düzlemsel | 2947 × 2575 | 0.59 | 2.7 | — |
| set2 | silindirik + tam H | 1369 × 1310 | 0.77 | 4.5 | 660 |
| set2 | **silindirik + kayma** | 1923 × 1324 | **0.89** | 4.4 | 660 |

"Dolu oran": canvas'ın en az bir görüntüyle kaplı kısmı. Süre: eşleştirme + RANSAC + odak araması + warping.

Silindirik + kayma her iki sette de en dolu ve en doğal görünen panoramayı veriyor. Düzlemsel panoramada (set2) uçlar 3.4 kata kadar geriliyor ve canvas'ın %41'i boş kalıyor. Silindir üzerinde tam H, gereksiz serbestlik (ölçek, eğim, perspektif) eklediği için zincir boyunca görüntüleri büküyor ve "küre" gibi yuvarlak bir şekil oluşturuyor.

| | |
|---|---|
| set1, silindirik + kayma (multi-band) | ![](img/reg_set1_cylindrical-translation.jpg) |
| set2, düzlemsel (multi-band) | ![](img/reg_set2_plane.jpg) |
| set2, silindirik + tam H | ![](img/reg_set2_cylindrical-homography.jpg) |
| set2, silindirik + kayma | ![](img/reg_set2_cylindrical-translation.jpg) |
| set1 maskeleri (blend'e giden girdi) | ![](img/reg_set1_masks.jpg) |

set2'deki gökyüzü bantları geometri hatası değil: fotoğraflar arasında güçlü pozlama farkı var (güneş). Bu, Kişi 3'ün gain compensation konusu.

## 3. Geliştirme süreci ve başarısız denemeler

### 3.1 Szeliski formülüyle odak: set1'de başarısız

İlk sürümde $f$, ikili homografilerden Szeliski formülüyle kestirildi. set2'de makul bir değer verdi (857 px), set1'de ise **312 px** buldu. Bu değerle silindirik panorama oval ve tamamen bozuk çıktı:

![f = 312 ile bozuk sonuç](img/reg_fail_set1_f312.jpg)

İnceleyince set1'deki ikili homografilerde $h_{21}\approx 0.3$ gibi büyük bir eğim terimi olduğu görüldü. Saf dönmede bu beklenmez. Fotoğraflar kişinin kendi etrafında dönerek çekilmiş, yani kamera her karede biraz yer değiştirmiş. Eşleşmelerin çoğu da 1–2 m uzaktaki yer döşemesinden geliyor. Bu durumda $H$ "dönme homografisi" değil, yer düzleminin homografisi oluyor ve $H = KRK^{-1}$ varsayımı bozuluyor.

**Çözüm:** Formül yerine yukarıdaki arama yöntemi (1.6). set1 için 828 px buldu, sonuç düzgün. Szeliski fonksiyonu karşılaştırma için `estimate_focal_szeliski` adıyla kodda tutuldu.

### 3.2 Silindir üzerinde tam homografi: set2'de dikey gerilme

İlk silindirik sürümde silindirik görüntüler arasında da Kişi 1'in tam homografisi kullanıldı. set2'de (pencereden, kamera aşağı eğik) zincir boyunca görüntüler dikeyde büyüdü ve panorama yuvarlaklaştı (Deney 5, dolu oran 0.77). Silindirik modelde dönme bir kayma olduğu için model saf kaymaya indirildi: dolu oran 0.89'a çıktı.

### 3.3 Düzlemsel warp set1'de çalışmıyor

6 görüntülük set1 düzlemsel panoramaya sığmıyor: bir köşenin homojen paydası negatif. İlk denemede bu durum kontrol edilmeden canvas hesaplanınca anlamsız büyüklükte bir canvas çıkıyordu. Payda kontrolü ve anlaşılır bir hata mesajı eklendi (`compute_canvas`, `test_canvas_rejects_points_behind_camera`).

### 3.4 Testle yakalanan yarım piksel kayma

Silindirik warp'ın ilk sürümünde çıktı genişliği ile giriş genişliğinin paritesi farklı olabiliyordu. O zaman çıktının merkezi ile girişin merkezi yarım piksel kayık kalıyordu, merkez sütun birebir korunmuyordu. `test_cylindrical_center_column_unchanged_and_mask` bunu yakaladı. Çıktı genişliği giriş ile aynı pariteye getirilerek düzeltildi.

## 4. Testler

`tests/test_registration.py`, 14 test:

- **Zincirleme:** Referans birim matris alıyor. Bilinen mutlak pozlardan türetilen ikililer zincirlenince gerçek $H_i$'ler geri bulunuyor.
- **Canvas:** Tüm köşeler canvas içinde ve koordinatlar negatif değil. Kameranın arkasına düşen nokta hata veriyor.
- **İnterpolasyon:** Tam sayı konumlarda birebir sonuç. Doğrusal rampada hatasız. Görüntü dışındaki noktalar geçersiz.
- **Warping:** Birim $H$ aynı görüntüyü veriyor. Tam sayı öteleme birebir doğru. `cv2.warpPerspective` ile ortalama fark < 1 gri seviye. Çıktı, `blend.py`'nin beklediği formata uyuyor.
- **Silindirik ve odak:** Merkez sütun korunuyor, maske dışı siyah. Sentetik saf dönmede $f$ %5'ten iyi bulunuyor.

## 5. Sınırlılıklar

- **Paralaks:** Kamera optik merkezi etrafında dönmezse ve yakın nesneler varsa, tek bir homografi ya da kayma tüm sahneyi hizalayamaz. set1'de uzaktaki binalar ve yakındaki döşeme aynı anda tam hizalanmıyor. Multi-band blending bunu görsel olarak gizliyor ama ortadan kaldırmıyor.
- **Zincir hatası:** Zincir hatası birikiyor. Global hizalama (bundle adjustment) ya da 360° kapanış düzeltmesi yapılmadı.
- **Sabit f varsayımı:** Silindirik modelde $f$ tüm görüntüler için aynı varsayılıyor ve kameranın yalnızca dikey eksen etrafında döndüğü kabul ediliyor. Belirgin eğim (pitch) olursa panoramanın üst ve alt kenarları dalgalanıyor (set2).
- **Hız:** Warping numpy ile ~0.2 s/görüntü (OpenCV'den ~20 kat yavaş). Bu ölçekte sorun değil.

*Not: Bu modülün kodunun ve bu rapor bölümünün geliştirilmesinde yapay zekâ asistanı (Claude) kullanıldı. Kullanım, ders sorumlusunun izniyle yapıldı.*
