# Mini Project 2: The Automated Image Enhancement System

Name: Ali Mohammed Abdelmgeed
ID: 120230129
Course: CSE 429 Computer Vision

## 1. What the system does

`main.py` takes a folder of images. For each image it measures four numbers, decides from them what is wrong, fixes it, and saves the result.

```
python main.py dataset output
```

Needs Python 3 with numpy and scikit-image.

The script has three modules:

| Module | Functions | Job |
| --- | --- | --- |
| Diagnosis | `contrast_metric`, `exposure_metric`, `noise_metric`, `sharpness_metric` | One number per metric |
| Controller | `enhance` | `if/else` thresholds that choose the treatments and their order |
| Treatment | `median_denoise`, `contrast_stretch`, `gamma_correction`, `histogram_equalization`, `gaussian_denoise`, `unsharp_mask` | The fixes |

It writes the enhanced images and two tables into the output folder: `results.csv` (the metrics of every image before and after) and `steps.csv` (the metrics after every single step, which are the numbers the decisions used).

The notebook `120230129-mini-2nd-project.ipynb` has the same functions, one per cell. Each one is tested on a 5x5 array first, where I check the numbers by hand, and then on real images.

`build_dataset.py` only makes the test images. It is not part of the pipeline.

## 2. Written by hand

I wrote every metric, filter and treatment with loops, `+ - * /`, `if` and indexing. This includes the gray conversion, the histogram, the percentiles, the mean, the variance, the padding, the sorting inside the median filter, the correlation and both kernels.

Libraries are used only for these jobs:

| Library call | Used for |
| --- | --- |
| `ski.io.imread`, `ski.io.imsave` | reading and saving image files |
| `os` | listing the input folder, creating the output folder |
| `np.zeros` | empty arrays that the loops fill |
| `math.exp`, `math.pi` | the values of the Gaussian kernel |
| `time` | the time per image |
| `sys.argv` | reading the two folder names from the command line |
| `plt` (notebook only) | showing images and drawing the gallery |
| `ski.data` (notebook Part 14 only) | loading extra sample photos for the tests outside the dataset |

The noise in the dataset also comes from my own random number generator (a linear congruential generator), not from a library.

## 3. The four metrics

All four are measured on the gray image, `0.299 R + 0.587 G + 0.114 B`.

**Contrast = p95 - p5.** The 95th percentile minus the 5th percentile of the gray values. I count the histogram, add it up into a cumulative histogram, and walk along it until 5 % (or 95 %) of the pixels are reached. A good photo uses most of the range from 0 to 255, so the number is large. A washed-out photo has all its values close together. Percentiles are used and not the minimum and maximum, because one dead pixel would change the maximum but cannot change p95.

**Exposure = mean.** The average gray value. Near 0 the photo is under-exposed, near 255 it is over-exposed.

**Noise = variance of (image - 3x3 median of the image).** The median filter removes anything that is only one pixel wide. So the difference between the image and its median is mostly noise, and its variance says how strong the noise is. A clean photo is not at zero, because fine texture is also removed by the median. The clean images measure 24 to 81.

**Sharpness = variance of the Laplacian.** The Laplacian `[[0,1,0],[1,-4,1],[0,1,0]]` is zero in flat areas and large at edges. A sharp photo has strong edges, so the Laplacian has a wide spread of values. Blur makes every edge a slow ramp, and the variance drops. The clean images measure 398 to 1906, and the blurred camera image measures 8.

**One helper that is not a metric.** `impulse_fraction` is the share of pixels that are pure black or white (0 to 2 or 253 to 255) and more than 40 gray levels away from their 3x3 median. Those are salt-and-pepper dots. It is only used to decide whether the median filter is needed.

## 4. Order of operations

```
measure
  1. salt-and-pepper dots?    -> median 3x3
  2. contrast low?            -> contrast stretch (1st to 99th percentile)
     still too dark / bright? -> gamma correction
     still not fixed?         -> histogram equalization (last resort)
  3. noise still high?        -> Gaussian 5x5
  4. normalised sharpness low, and noise not high? -> unsharp mask (strong or light)
```

The metrics are measured again after each step.

**Why salt-and-pepper first.** Black and white dots push p5 to 0 and p95 to 255. With them in the image the contrast reads as perfect and the mean is pulled toward the middle, so a dark or flat image would never be fixed. Image 19 is made to show this: the dark astronaut with 12 % dots reads contrast 255 and exposure 45.8. After the median filter it reads contrast 65 and exposure 34.7, the true values, and the stretch can do its work. The impulse check does not depend on the contrast, so it is safe to run first.

**Why contrast and exposure before the other noise.** The noise metric only means something once the image uses a normal range of values. The dark noisy cat (image 14) has a noise metric of 30 at the start, lower than four of the five clean images. After the stretch the same noise measures 534.

**Why noise before sharpening.** Unsharp masking adds `k * (image - blurred image)` to the image. Noise is exactly the kind of fast change that the blur removes, so that term contains the noise and sharpening makes it stronger. Image 13 shows this: with its salt-and-pepper dots the sharpness reads 23490, which looks very sharp. After the median filter it reads 14, the true value, and only then does the controller sharpen. The controller also refuses to sharpen while the noise metric is above its threshold.

**Why three steps for exposure.** I use the weakest fix that works. The stretch is a straight line, so it keeps the look of the photo. Gamma bends the line and can lift shadows without clipping, which a line cannot. Equalization changes the whole histogram and can change the look and the colors a lot, so it is only used when gamma (limited to 0.4 to 2.5) cannot bring the mean into the normal range.

## 5. Normalised sharpness

The sharpness metric depends on the contrast. If every value of an image is multiplied by a gain, the Laplacian is multiplied by the same gain and its variance by gain squared. This fools a fixed threshold in both directions:

- The low-contrast coffee (image 9) is not blurry at all, but its sharpness is 140 because its values are squeezed together. The clean coffee measures 1532.
- The clock photo (image 18) has real motion blur and measures 24. After the stretch it measures 123, and with a stronger stretch it can pass a threshold meant for sharp images.

The metric stays as the brief defines it. For the decision only, the controller scales it to what it would be if the image used the full range:

```
normalised sharpness = sharpness * (255 / contrast)^2
```

With this the low-contrast coffee reads 2705 before the stretch and 2694 after it, the same as the clean coffee (2647). The clock reads 321 before and 308 after. So the number no longer changes when the contrast changes, and one threshold works before and after a stretch.

## 6. The thresholds and why

I put each threshold in the gap between the images that have the defect and the images that do not. The values are the ones the controller sees at the moment of the decision. They are all in `output/steps.csv` (and the impulse percentages in `output/results.csv`).

| Threshold | Value | Images with the defect | Images without it |
| --- | --- | --- | --- |
| `IMPULSE_MIN` | 2 % | 3 salt-and-pepper images: 5.40 %, 6.00 %, 8.69 % | all 16 others: 0.36 % or less |
| `CONTRAST_LOW` | 90 | 8 low-contrast images: 27, 37, 41, 43, 58, 65, 65, 70 | lowest other value: 105 (cat after the median filter); clean cat: 108 |
| `EXPOSURE_DARK` | 62 | very dark coffee: 51.0 | lowest other values: 74.2 (clock after stretching), 74.5 (cell after stretching); lowest clean image: 96.9 |
| `EXPOSURE_BRIGHT` | 177 | very bright camera: 188.3 | highest other value: 166.5 (moon after stretching); highest clean image: 129.1 |
| `NOISE_HIGH` | 300 | noisy coins: 456.0; dark noisy cat after stretching: 534.3 | highest other value: 81.3 (clean coins) |
| `SHARPNESS_LOW` | 500 (normalised) | blurry or soft: 14, 28, 82, 114, 299, 308, 379 | lowest other value: 659 (cat after the median filter); lowest clean image: 1184 |
| `SHARPNESS_VERY_LOW` | 50 (normalised) | heavily blurred: 14 and 28 | soft: 82 and above |

Notes on these choices:

- **`CONTRAST_LOW` = 90.** The gap is 70 to 105. The 8 images include the two dark ones (65 and 41), because a dark image made by multiplying has low contrast as well. The stretch fixes their brightness at the same time: the dark astronaut goes from exposure 34.7 to 117.8.
- **`EXPOSURE_DARK` = 62 and `EXPOSURE_BRIGHT` = 177.** Each is the middle of its gap (51.0 to 74.2, and 166.5 to 188.3). Only one image is on the defect side of each, so these two thresholds rest on less evidence than the others.
- **`NOISE_HIGH` = 300.** The gap in the dataset is wide, 81 to 456. I put the threshold in the upper half because of a test outside the dataset (Part 14 of the notebook): a clean photo of grass (`ski.data.grass()`) measures 261, since the median filter removes thin blades of grass the same way it removes noise. At 300 that photo is left alone.
- **`SHARPNESS_LOW` = 500.** The values below are true blur (14, 28, 82, the clock at 308, the cell at 114) and images that became soft after Gaussian smoothing (299 and 379). The cat after the median filter is at 659 and is left alone. The clean images start at 1184.
- **Two sharpening levels.** Images at 14 and 28 are heavily blurred and get a strong unsharp mask (9x9 kernel, sigma 2, k = 1.5). The others get a light one (5x5, sigma 1, k = 0.7).

## 7. The treatments

| Treatment | Formula | Used when |
| --- | --- | --- |
| Median 3x3 | sort the 9 neighbors (insertion sort), take the middle one | impulses > 2 % |
| Contrast stretch | `out = (x - p1) * 255 / (p99 - p1)`, clamped to 0..255 | contrast < 90 |
| Gamma correction | `out = 255 * (x / 255) ^ gamma` | mean < 62 or > 177 |
| Histogram equalization | `out = 255 * CDF(x) / N` | mean still out of range after gamma |
| Gaussian 5x5, sigma 1 | correlation with `exp(-(x²+y²)/(2σ²)) / (2πσ²)`, normalised by its sum | noise > 300 |
| Unsharp mask | `out = img + k * (img - gaussian(img))`, clamped | normalised sharpness < 500 and noise ≤ 300 |

**The stretch uses p1 and p99, the metric uses p5 and p95.** Stretching between p5 and p95 pushes 10 % of the pixels to pure black or white. I measured both on the dark astronaut (Part 14 of the notebook): with p5 and p95 the result is 18.9 gray levels away from the clean image, with p1 and p99 it is 2.5.

**The gamma is not fixed.** `choose_gamma` finds the gamma that brings the mean to 115: it tries the middle of the allowed range, calculates the mean the image would have from its histogram, and keeps the half that contains the target. After 20 halvings the value is found.

Stretching, gamma and equalization are done with a 256-entry lookup table, as in Lab 4. For a color image the table is built from the gray image and applied to all three channels, so the colors keep their balance. The filters run on each channel separately. Borders are handled by repeating the edge pixels. Images are processed at their own size and nothing is resized.

## 8. The dataset

19 images in `dataset/`, made by `build_dataset.py`.

| Group | Images | How they were made |
| --- | --- | --- |
| Clean (5) | astronaut, camera, coffee, cat, coins | unchanged |
| One defect (7) | dark, very dark, very bright, low contrast, salt-and-pepper, Gaussian noise, blur | from the clean images, with my own functions |
| Two defects (4) | blur + salt-and-pepper, dark + Gaussian noise, low contrast + blur, dark + salt-and-pepper | the same functions, one after the other |
| Real photos (3) | moon (washed out), cell under a microscope (dark and flat), clock (motion blur) | unchanged |

The degradations are written by hand too: `factor * x + offset` for dark and low contrast, the gamma function for very dark and very bright, random black and white pixels for salt-and-pepper (6 % or 12 %), a random number times sigma added to every value for Gaussian noise, and a 9x9 Gaussian kernel for blur. The clean and real photos are the sample photos that come with scikit-image, saved as files in `source/`.

## 9. Results

The four metrics of every image before and after, from `output/results.csv`. The last column before the diagnosis is the share of impulse pixels.

| Image | Contrast | Exposure | Noise | Sharpness | Impulses % | Diagnosis | Treatment | Contrast after | Exposure after | Noise after | Sharpness after |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 01 clean astronaut | 217 | 115.4 | 37.7 | 857.5 | 0.01 | good | none | 217 | 115.4 | 37.7 | 857.5 |
| 02 clean camera | 201 | 129.1 | 57.1 | 1128.5 | 0.00 | good | none | 201 | 129.1 | 57.1 | 1128.5 |
| 03 clean coffee | 194 | 103.7 | 61.8 | 1531.9 | 0.01 | good | none | 194 | 103.7 | 61.8 | 1531.9 |
| 04 clean cat | 108 | 119.5 | 23.9 | 397.9 | 0.00 | good | none | 108 | 119.5 | 23.9 | 397.9 |
| 05 clean coins | 161 | 96.9 | 81.3 | 1905.7 | 0.00 | good | none | 161 | 96.9 | 81.3 | 1905.7 |
| 06 dark astronaut | 65 | 34.7 | 3.5 | 78.9 | 0.00 | low contrast | contrast stretch | 221 | 117.8 | 39.6 | 898.9 |
| 07 verydark coffee | 156 | 51.0 | 67.7 | 1609.0 | 0.00 | too dark | gamma 0.40 | 199 | 101.6 | 65.6 | 1611.6 |
| 08 verybright camera | 152 | 188.3 | 18.2 | 383.9 | 0.00 | too bright | gamma 2.50 | 200 | 137.2 | 51.1 | 1015.4 |
| 09 lowcontrast coffee | 58 | 121.1 | 5.7 | 139.9 | 0.00 | low contrast | contrast stretch | 209 | 106.2 | 72.9 | 1809.4 |
| 10 saltpepper cat | 135 | 119.9 | 1054.0 | 21318.6 | 6.00 | salt-and-pepper noise | median 3x3 | 105 | 119.5 | 4.1 | 111.8 |
| 11 gaussnoise coins | 179 | 97.0 | 456.0 | 9740.2 | 0.36 | noise + soft | gaussian 5x5 → light unsharp mask | 155 | 97.0 | 14.1 | 258.1 |
| 12 blur camera | 197 | 129.1 | 0.3 | 8.1 | 0.00 | very blurry | strong unsharp mask | 201 | 129.1 | 1.2 | 31.2 |
| 13 blur saltpepper coffee | 223 | 105.1 | 1180.4 | 23490.4 | 5.40 | salt-and-pepper noise + very blurry | median 3x3 → strong unsharp mask | 186 | 103.6 | 2.1 | 64.8 |
| 14 dark gaussnoise cat | 41 | 41.9 | 30.1 | 621.8 | 0.00 | low contrast + noise + soft | contrast stretch → gaussian 5x5 → light unsharp mask | 155 | 144.0 | 15.8 | 210.6 |
| 15 lowcontrast blur coins | 43 | 119.1 | 0.0 | 2.3 | 0.00 | low contrast + soft | contrast stretch → light unsharp mask | 221 | 107.6 | 2.8 | 132.0 |
| 16 real moon lowcontrast | 27 | 112.2 | 6.1 | 64.8 | 0.00 | low contrast | contrast stretch | 83 | 166.5 | 38.4 | 406.4 |
| 17 real cell dark | 37 | 68.0 | 0.0 | 1.9 | 0.00 | low contrast + soft | contrast stretch → light unsharp mask | 53 | 74.5 | 0.3 | 11.8 |
| 18 real clock motionblur | 70 | 146.3 | 1.1 | 24.2 | 0.00 | low contrast + soft | contrast stretch → light unsharp mask | 162 | 74.2 | 15.7 | 325.0 |
| 19 dark saltpepper astronaut | 255 | 45.8 | 2902.0 | 57994.2 | 8.69 | salt-and-pepper noise + low contrast | median 3x3 → contrast stretch | 224 | 119.3 | 13.8 | 589.8 |

All 5 clean images came out exactly as they went in. The 11 images I degraded myself were all diagnosed with the defects I had added. Images 11 and 14 also got the label "soft", because Gaussian smoothing leaves the image softer and the controller sharpens it lightly afterwards.

For those 11 images I still have the clean image, so I can measure how far each one is from it, as the mean absolute difference in gray levels:

| Image | Before | After |
| --- | --- | --- |
| 06 dark astronaut | 80.2 | 2.5 |
| 07 verydark coffee | 49.2 | 2.7 |
| 08 verybright camera | 59.3 | 8.1 |
| 09 lowcontrast coffee | 49.7 | 5.6 |
| 10 saltpepper cat | 7.7 | 2.7 |
| 11 gaussnoise coins | 15.9 | 8.5 |
| 12 blur camera | 6.5 | 5.6 |
| 13 blur saltpepper coffee | 14.3 | 6.4 |
| 14 dark gaussnoise cat | 74.9 | 26.5 |
| 15 lowcontrast blur coins | 39.7 | 23.4 |
| 19 dark saltpepper astronaut | 85.8 | 5.7 |

Every one of them ends closer to the clean image. The gallery (`gallery.png`, also saved as `output/gallery.png`, and one file per image in `gallery/`) shows each original beside its result with the four metrics and the applied steps.

### The three real photos

- **Moon (16).** Contrast 27. The stretch raises it to 83 and the craters become clear. It stays just under the threshold of 90, because p1 and p99 are set by a few very dark and very bright spots while most pixels sit in a narrow band.
- **Cell (17).** Contrast 37, mean 68. Almost the whole image is flat gray background (90 % of the pixels are between 39 and 76) with one bright cell, so p1 and p99 are already far apart (15 and 196). The stretch can only raise the contrast to 52. The result is a little brighter and the cell stands out more, and the flat background stays flat. The normalised sharpness is 114, so the image also gets a light unsharp mask.
- **Clock (18).** Contrast 70 and motion blur. After the stretch the normalised sharpness is 308, below 500, so the light unsharp mask is applied.

## 10. Failure cases

The tests on photos outside the dataset are in Part 14 of the notebook, which prints every number quoted here.

**Flat scenes still read as low contrast.** The moon and the cell end at contrast 83 and 53, both below the threshold, after the stretch has done what it can. The contrast metric cannot tell a washed-out photo from a scene that is mostly one flat surface. The controller does not stretch twice, so nothing bad happens, but the metric keeps reporting a defect.

**A scene that should be dark.** I tried a night-sky photo (`ski.data.hubble_deep_field()`, mean 19). The controller called it too dark, stretched it and applied gamma 0.40. The mean went to 84 and the black sky turned gray. The brightening also raised the noise metric to 332, so the image was smoothed as well. The exposure metric does not know what the photo is supposed to look like.

**Clean photos with low contrast.** A clean photo of a brick wall (`ski.data.brick()`) has contrast 81 and a clean photo of a rocket at dusk (`ski.data.rocket()`) has 80. Both are below 90 and get stretched although nothing is wrong with them.

**Text.** I tried two sample photos of text. `ski.data.page()` is a printed page. Its noise metric is 392.5 although the photo is not noisy, because the thin strokes of the letters are removed by the median filter the same way noise is. The controller smoothed it, and the letters got blurry: the normalised sharpness fell from 9897 to 749. `ski.data.text()` is a photo of handwriting with contrast 72. It was stretched, which raised the mean to 192.0, so gamma 2.50 brought it back to 139.4. The writing is easier to read, but the grain of the paper is stronger too: the noise metric went from 23.6 to 192.3. That is still below 300, so it was not smoothed.

**Weak noise is missed.** Gaussian noise with sigma 10 on the camera image gives a noise metric of 149, and sigma 15 gives 259. Both are below 300, so nothing is done. Sigma 20 gives 408 and is fixed. Lowering the threshold would catch the weaker noise but would also smooth the grass photo (261).

**Blur is not undone.** Unsharp masking makes the remaining edges steeper, but detail that the blur removed is gone. The blurred camera image only moves from 6.5 to 5.6 gray levels away from the clean one.

**Noise plus darkness is the hardest mix.** The dark noisy cat ends 26.5 gray levels away from the clean image, the worst result of the 11. Stretching it multiplies the noise, and the Gaussian filter that removes the noise also removes fine fur detail.

## 11. Check against library functions

Nothing in the pipeline uses these. In the last part of the notebook I ran my functions and the library versions on the same 512x512 image and printed the biggest difference.

| My function | Compared with | Biggest difference |
| --- | --- | --- |
| `median_filter` | `scipy.ndimage.median_filter`, `cv2.medianBlur` | 0 |
| `correlate` with the Laplacian kernel | `scipy.ndimage.correlate`, `cv2.Laplacian` | 0 |
| `correlate` with the Gaussian kernel | `scipy.ndimage.correlate` / `cv2.GaussianBlur` | 0 / 2e-13 |
| `mean_value`, `variance` | `np.mean`, `np.var` | same to 4 decimals |
| `percentile` (5, 50, 95) | `np.percentile` | same values (12, 152, 213) |
| `noise_metric` | `cv2.medianBlur` + `np.var` | 57.13 both |
| `sharpness_metric` | `cv2.Laplacian` + `np.var` | 1128.54 both |
| `histogram_equalization` | `ski.exposure.equalize_hist` / `cv2.equalizeHist` | 0.5 (rounding) / 0 |
| `contrast_stretch` | `ski.exposure.rescale_intensity` | 0.5 (rounding) |

## 12. Files

| File | What it is |
| --- | --- |
| `main.py` | the pipeline: `python main.py input_dir output_dir` |
| `build_dataset.py` | makes the 19 test images from `source/`. Not part of the pipeline |
| `120230129-mini-2nd-project.ipynb` | the same functions in lab style, with tests, the gallery and observations |
| `source/` | the clean and real photos the dataset is made from |
| `dataset/` | the 19 test images |
| `output/` | the 19 results, `results.csv`, `steps.csv` and `gallery.png` |
| `gallery.png`, `gallery/` | original beside result, with metrics and steps |
| `REPORT.md` | this report |

`main.py` and `build_dataset.py` need Python with `numpy` and `scikit-image`. The notebook also needs `matplotlib`. The 19 images took 137 seconds in total on my laptop, between 1 and 27 seconds each.
