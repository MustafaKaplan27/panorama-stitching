# Blending: Image Fusion and Gain Compensation

*Mohamed (blending). Code: `blend.py`, `experiments/blend_inputs.py`, `experiments/blend_compare.py`, `experiments/gain_experiment.py`, `experiments/blend_vs_opencv.py`, `tests/test_blend.py`*

## 1. What is blending and why we need it

After warping (Zahra) all photos are on one big canvas. Where two photos overlap we have two colours for the same pixel. If we just put one photo on top of the other we see a hard line (a seam). There are two reasons for this:

- the photos are not 100% aligned, maybe a few pixels off
- the phone changes the exposure between shots, so one photo is a bit brighter than the other

Blending decides the final colour of each pixel so the seams are not visible. Gain compensation fixes the brightness differences before the blending.

Input of our part is the output of `warp_to_canvas()`:

- `warped_images`: N images, all with the canvas size, black where the photo is not there
- `masks`: N true/false images, true where the photo covers the canvas

Output is one panorama image.

All algorithms in `blend.py` are written by us with numpy. We use OpenCV only in tests and experiments to compare our results.

## 2. Methods

### 2.1 Naive (baseline)

Every photo is pasted on top of the photos before it. This was already in the project skeleton. We keep it to show the problem.

### 2.2 Average

In the overlap every photo gets the same weight:

$$I(x) = \frac{1}{n(x)} \sum_{i} I_i(x)$$

where $n(x)$ is the number of photos that cover pixel $x$. The hard line goes away but moving things and misaligned objects become "ghosts" (you see them two times, half transparent).

### 2.3 Feather blending

The idea is that a photo is better in its centre than at its border. So the weight of photo $i$ at pixel $x$ is the distance from $x$ to the border of photo $i$:

$$w_i(x) = \text{distance from } x \text{ to the nearest pixel outside photo } i$$

$$I(x) = \frac{\sum_i w_i(x)\, I_i(x)}{\sum_i w_i(x)}$$

In an overlap one photo fades out and the other fades in, so there is no hard line.

**Distance transform.** We wrote our own (`distance_transform`). It is the two pass chamfer method with 8 neighbours. A straight step costs 1 and a diagonal step costs $\sqrt{2}$. The first pass goes from top to bottom and the second from bottom to top. The result is max ~8% bigger than the exact distance, this is fine for weights. A loop over every pixel in Python is very slow, so we use a trick inside each row:

$$d_j = \min(d_j,\ d_{j-1} + 1) \quad\Longleftrightarrow\quad d_j = j + \min_{k \le j}(d_k - k)$$

The right side is a running minimum and numpy can do it in one call (`np.minimum.accumulate`). With this a full canvas of 6 × 1800 × 4000 pixels takes about 1 second.

Below is the weight of each photo in set1 (one colour per photo). Where the colours mix, feathering fades from one photo to the next.

![feather weights](img/blend_set1_feather_weights.jpg)

### 2.4 Multi-band blending

Feathering has one problem. It uses one fade width for everything:

- wide fade: good for the sky and for brightness differences, but small details show two times (ghosting)
- narrow fade: details stay sharp but you can see a step in colour

Multi-band blending (Burt and Adelson 1983, also used by Brown and Lowe 2007) uses a different fade width for different details. Fine details get a sharp cut and big smooth areas get a wide fade.

**Gaussian pyramid.** We blur the image with the 5 tap filter $[1, 4, 6, 4, 1]/16$ (in x and then in y) and keep every second pixel. We repeat this, so we get the image in full size, 1/2, 1/4 and so on:

$$G_0 = I, \qquad G_{k+1} = \text{downsample}(G_k)$$

**Laplacian pyramid.** Each level keeps only what is lost between two Gaussian levels:

$$L_k = G_k - \text{upsample}(G_{k+1}), \qquad L_{top} = G_{top}$$

$L_0$ has the finest details (edges, texture) and $L_{top}$ has the big smooth colours. If we upsample and add all levels again we get back the exact image (we tested this, the error is about 0.00002).

**Steps:**

1. Seams: every pixel goes to one photo, the one where the pixel is most far from the border (`seam_masks`). This puts the seam in the middle of the overlap.
2. Laplacian pyramid of every photo.
3. Gaussian pyramid of every seam mask. The mask gets more and more blurry in the higher levels.
4. Blend each level with its own mask:
$$L_k^{blend} = \frac{\sum_i G_k(M_i)\, L_k(I_i)}{\sum_i G_k(M_i)}$$
5. Collapse the pyramid (upsample and add from the top level down).

We use 5 levels.

**Filling outside the photo.** Outside its area a warped photo is black. The blurry levels would mix this black into the panorama and make dark halos at the photo borders. So before the pyramid we fill the black area with the colours of the photo itself (`fill_outside`, "push pull"). We make the photo smaller and smaller and average only the real pixels. Then we go back up and fill the holes with the colour from the level below.

**Speed.** Each photo only covers a part of the canvas. So we only work on a box around each photo with a safety margin. The box starts at a multiple of $2^5$ so all pyramid levels still fit on the canvas. On set1 this made multi-band go from 44 s to 12 s. The difference to the full canvas version was max 4 grey levels, on 53 of ~7.6 million pixels.

### 2.5 Gain compensation

The phone changes the exposure automatically. So the same wall can be brighter in one photo. We give every photo one number $g_i$ (the gain) and multiply the photo with it. The method is from Brown and Lowe (2007). We want two things:

1. in every overlap both photos have the same brightness: $g_i I_{ij} \approx g_j I_{ji}$
2. the gains stay close to 1 (otherwise all gains = 0 is also a "solution", a black panorama)

$I_{ij}$ is the mean brightness of photo $i$ in the overlap with photo $j$ and $N_{ij}$ is the number of pixels in this overlap. We minimise:

$$E = \frac{1}{2} \sum_{i,j} N_{ij} \left[ \frac{(g_i I_{ij} - g_j I_{ji})^2}{\sigma_N^2} + \frac{(1 - g_i)^2}{\sigma_g^2} \right]$$

with $\sigma_N = 10$ (noise in grey levels) and $\sigma_g = 0.1$ (gains can move about 10%). $E$ is quadratic so we set $\partial E / \partial g_i = 0$. This gives one linear equation per photo:

$$g_i \sum_j N_{ij}\left(\frac{2 I_{ij}^2}{\sigma_N^2} + \frac{1}{\sigma_g^2}\right) - \sum_j g_j \frac{2 N_{ij} I_{ij} I_{ji}}{\sigma_N^2} = \sum_j \frac{N_{ij}}{\sigma_g^2}$$

This is a small $N \times N$ system, we solve it with `np.linalg.solve`.

Small details:
- the outer 2 pixels of every photo are not used for $I_{ij}$, because the warping makes them a bit darker (`shrink_mask`)
- overlaps smaller than 100 pixels are ignored
- with `per_channel=True` we compute one gain per colour channel (B, G, R). This also fixes small colour shifts from the white balance.

## 3. Test data

- **set1**: 6 outdoor photos from Mustafa. Only photos 2 to 6 are used, see 5.1.
- **set2**: 5 photos taken by Mohamed, view from a window. Photo 2 is much brighter because of the auto exposure. This is a good real test for gain compensation.

![set2 photos](img/blend_set2_photos.jpg)

Zahra's warping was not ready when we started. So `experiments/blend_inputs.py` uses Mustafa's `estimate_homography()` and `cv2.warpPerspective` as a temporary replacement. This is only test tooling. When `registration.py` is finished the script uses it automatically.

Commands:

```bash
python experiments/blend_inputs.py data/set1 --photos 2-6
python experiments/blend_compare.py data/set1 --photos 2-6 --zoom 2700,950,600,600
python experiments/gain_experiment.py data/set1 --photos 2-6 --darken 4 --factor 0.6 --method naive
python experiments/gain_experiment.py data/set2 --method naive --per-channel
python experiments/blend_vs_opencv.py data/set1 --photos 2-6 --zoom 2700,950,600,600
python -m pytest tests/test_blend.py -v
```

## 4. Results

### 4.1 Blending methods on set1

Same close up for all methods (from left: naive, average, feather, multiband):

![methods close up](img/blend_set1_zoom_methods.jpg)

- **naive**: thin seam line in the sky
- **average**: seam almost gone but the lamp post is there two times
- **feather**: no seam but still two lamp posts (ghosting)
- **multiband**: no seam and only one lamp post

The lamp post is doubled because the photos are a few pixels off (alignment error, not a blending error). Average and feather mix the two photos there, so you see both copies. Multi-band takes the fine details from one photo only.

Full multi-band panorama of set1 (photos 2 to 6):

![set1 multiband](img/blend_set1_multiband.jpg)

### 4.2 Gain compensation

**set1, real photos.** The exposure in set1 is almost the same in all photos so the gains are small:

| photo | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|
| our gain | 1.000 | 1.014 | 1.020 | 0.997 | 0.956 |
| OpenCV gain | 1.000 | 1.015 | 1.022 | 0.999 | 0.959 |

(both scaled so photo 2 = 1). Brightness difference in the overlaps went from 4.69 to 1.14 grey levels. Our gains are max 0.004 away from OpenCV.

**set1, stress test.** We made photo 4 darker on purpose (60% brightness). With naive blending you see the dark box very well. After gain compensation it is almost gone:

![gain stress test](img/blend_gain_set1_darkened.jpg)

Difference in the overlaps: 30.74 → 8.53 grey levels. The ideal gain for photo 4 is 1/0.6 = 1.667 but we got 1.488. The reason is $\sigma_g = 0.1$, which pulls the gains to 1. With a bigger $\sigma_g$ we get closer:

| $\sigma_g$ | 0.05 | 0.10 | 0.20 | 0.50 | 1.00 |
|---|---|---|---|---|---|
| gain of photo 4 | 1.252 | 1.488 | 1.634 | 1.692 | 1.701 |

We still use 0.1 (value from the paper) because real exposure changes are small and we don't want the gains to drift.

**set2, real exposure change.** Photo 2 is much brighter:

| photo | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| our gain | 1.000 | 0.743 | 0.968 | 0.888 | 0.883 |
| OpenCV gain | 1.000 | 0.746 | 0.980 | 0.903 | 0.898 |

Difference in the overlaps: 18.86 → 2.49 grey levels (2.69 with per channel gains).

![set2 naive gain](img/blend_gain_set2_naive.jpg)

With feather blending and per channel gain the bright patch in the sky is almost gone:

![set2 feather gain](img/blend_gain_set2_feather.jpg)

### 4.3 Feather vs multi-band on set2

On set2 multi-band is **not** better than feather. It leaves a pinkish patch near the horizon:

![set2 feather vs multiband](img/blend_set2_feather_vs_multiband.jpg)

58% of the pixels in photo 2 are overexposed (one channel ≥ 250, in the other photos it is 0.5% to 1.6%). These pixels lost their real colour and no gain can bring it back. Multi-band takes the fine details only from photo 2 in its area, so the wrong colour stays. Feather averages photo 2 with its neighbours so the wrong colour gets weaker. So multi-band is not always the best choice.

### 4.4 Comparison with OpenCV

We compared with `cv2.detail.FeatherBlender` (default sharpness 0.02) and `cv2.detail.MultiBandBlender` (5 bands). Both multi-band versions get our seam masks, so we compare only the blending. We measure:

- **artificial edges**: pixels in the overlaps (per 10,000) where the jump to the next pixel is more than 5 grey levels stronger than in any of the original photos. This counts seams that the blending made. Lower is better.
- **overlap sharpness**: detail ($|\text{Laplacian}|$) in the overlaps divided by the average detail of the original photos there. 1.00 means as sharp as the photos.
- **PSNR vs OpenCV**: how similar our result is to OpenCV's for the same method. Above ~35 dB you can't see a difference.

**set1 (photos 2 to 6), canvas 5713 × 3384:**

| method | time (s) | artificial edges | overlap sharpness | PSNR vs OpenCV (dB) |
|---|---|---|---|---|
| naive (ours) | 0.8 | 4.4 | 1.02 | |
| feather (ours) | 4.2 | 0.0 | 0.80 | |
| feather (OpenCV) | 0.9 | 0.2 | 0.77 | 38.2 |
| multiband (ours) | 13.4 | 0.9 | 0.96 | |
| multiband (OpenCV) | 4.5 | 0.7 | 0.85 | 39.8 |

**set2, canvas 2951 × 2588:**

| method | time (s) | artificial edges | overlap sharpness | PSNR vs OpenCV (dB) |
|---|---|---|---|---|
| naive (ours) | 0.3 | 2.5 | 1.01 | |
| feather (ours) | 1.7 | 0.1 | 0.87 | |
| feather (OpenCV) | 0.4 | 0.2 | 0.86 | 35.2 |
| multiband (ours) | 4.9 | 0.6 | 0.96 | |
| multiband (OpenCV) | 1.8 | 0.5 | 0.81 | 39.5 |

![opencv comparison set1](img/blend_opencv_set1_zoom.jpg)

What we see:

- naive makes the most artificial edges. Feather has almost none but loses 13 to 20% of the detail (ghosting). Multi-band has very few edges and keeps 96% of the detail.
- our results are very close to OpenCV (35 to 40 dB). In the close ups you can't see a difference.
- OpenCV is 3 to 5 times faster. It is compiled C++ and ours is Python with numpy.
- our multi-band kept more detail than OpenCV's (0.96 vs 0.85 and 0.81). We did not find out why.

### 4.5 Tests

`tests/test_blend.py` has 24 tests for our part (30 together with Mustafa's 6 tests). Some examples:

- distance transform is within 9% of OpenCV's exact one
- feather fades smoothly, no jump bigger than 6 grey levels
- same photo two times → blending does not change it
- gain compensation finds the right gain for a darker photo
- Laplacian pyramid → collapse gives back the same image
- multi-band keeps a thin line sharp where feather makes it weak
- empty canvas stays black, grayscale and odd image sizes work

## 5. Development and failed attempts

### 5.1 set1 photo 1 does not fit on a flat canvas (commit `36306d5`)

With all 6 photos the canvas would be 37868 × 14153 pixels. Photo 1 is stretched a lot because the camera turned too much for one flat plane. For blending tests we use photos 2 to 6 (5713 × 3384). To use all 6 photos Zahra's `cylindrical_warp` is needed.

### 5.2 The first gain test showed nothing (commit `765cde9`)

We first showed the gain result with feather blending. Feather spreads a brightness step over a wide area, so the darker photo looked only like a soft shadow and it was hard to see any difference. With naive blending the darker photo is a clear box and the effect of the gains is easy to see. Also the set1 photos have almost the same exposure, so we needed a set with a real exposure change (set2).

### 5.3 Too much memory and too slow (commit `18bb5dc`)

The first feather version put all 5 photos in one float64 array. On set1 this needed 5.8 GB of RAM, too much for a normal laptop. Now the photos are added one by one in float32 and it needs under 2 GB. The first multi-band version worked on the full canvas for every photo and took 44 s. With the box around each photo it takes 12 s.

### 5.4 Seam bug at the top and bottom edge (commit `18bb5dc`)

A test with two equal photos failed: some pixels in the first and last rows were wrong by up to 21 grey levels. In the first version the canvas edge counted as a photo border. So in the top and bottom row all photos had distance 1 and the first photo won a thin strip until its own border. The blurry levels of multi-band then took colours from outside the photo. Fix: for the seams the canvas edge is not a border (`distance_transform(mask, edge_is_border=False)`).

### 5.5 The first seam measure was wrong (commit `452a56d`)

We first measured the seams along our own seam lines. But naive has its seams somewhere else (at the photo borders). So multi-band looked worse than naive (1.58 vs 1.21), the opposite of what we see. The second try was the average extra jump over the whole overlap, but all values were around 0.0x because a seam is only a 1 pixel line. The final measure counts the pixels over a threshold and it matches the pictures.

## 6. Limits

- Blending can only hide alignment errors, it can not fix them. The doubled lamp post comes from the alignment.
- Overexposed pixels lost their colour. Gain compensation can not get it back (set2 photo 2).
- Gain compensation uses one number per photo (or per channel). It can not fix brightness that changes inside one photo, for example vignetting.
- The seam is always in the middle of the overlap. A smarter seam could go around objects, for example through the sky.

## References

- P. J. Burt, E. H. Adelson. "A Multiresolution Spline With Application to Image Mosaics". ACM Transactions on Graphics, 1983.
- M. Brown, D. G. Lowe. "Automatic Panoramic Image Stitching using Invariant Features". International Journal of Computer Vision, 2007.
- R. Szeliski. "Image Alignment and Stitching: A Tutorial". Foundations and Trends in Computer Graphics and Vision, 2006.
- G. Borgefors. "Distance Transformations in Digital Images". Computer Vision, Graphics, and Image Processing, 1986.
