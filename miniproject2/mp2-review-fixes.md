# Mini Project 2: review of main.py (version saved 06:18) and fixes for Claude Code

I ran main.py on the 18 dataset images. Total time: 2 min 18 s.

## What already passes
- From-scratch rule: only ski.io.imread/imsave, np.zeros, math, os, time. No ready-made filters.
- The 4 metrics match the brief exactly (p95-p5, mean, var(img - median3x3), var(Laplacian)).
- Noise is removed before sharpening, and sharpening is skipped while the image is still noisy.
- The 5 clean images come out unchanged (metrics before = after, treatment "none").
- Metrics are measured again after every step.

## Fixes (paste this list into Claude Code)

1. **Crash.** `for_each_channel` makes `out` with the INPUT size. When `limit_size` resizes a colour image (03_clean_coffee 400x600, 17_real_cell 660x550) it crashes with `IndexError: index 512 is out of bounds`. Create `out` from the shape of the first channel result.

2. **Remove `limit_size` / MAX_SIDE.** The full run takes about 2 minutes, so resizing is not needed. It also (a) makes the output a different size from the input, so "perfect" images are no longer untouched, and (b) bilinear resizing smears salt-and-pepper dots, so `13_blur_saltpepper_coffee` is diagnosed as Gaussian noise and the dots stay in the result.

3. **Salt-and-pepper first.** Check `impulse_fraction` before contrast/exposure (the 06:10 version did this). Black/white dots push p5 to 0 and p95 to 255, so a dark or low-contrast image with salt-and-pepper noise would never be stretched.

4. **Stretch with p1/p99, not p5/p95.** The metric stays p95 - p5 as the brief says, but the treatment with p5/p95 clips 10 % of the pixels to pure black/white (see moon and cell: contrast_after = 255, white blob in the cell image). Use 1 and 99 in `contrast_stretch`.

5. **Blur check is fooled by the stretch.** Stretching multiplies the Laplacian variance by (gain)^2. `18_real_clock_motionblur` goes from sharpness 24 to 263 after the stretch, passes the 200 threshold, and is never sharpened. Keep the metric as defined, but in the controller compare `sharpness * (255 / contrast)^2` (contrast-normalised) against a threshold around 600, and explain this in the report. Values: clean images 1183-2218, clock 321, cell 123, blur_camera 7, lowcontrast_blur_coins 77, lowcontrast_coffee 1600 (not blurry, only low contrast).

6. **build_dataset.py no longer runs.** It imports `gaussian_blur, per_channel, to_uint8` from main, which no longer exist with those names/signatures. It also mentions evaluate.py and REPORT.md, which do not exist yet. Say in the report that build_dataset.py only makes test images and is not part of the pipeline.

7. **Missing deliverables:**
   - Benchmark gallery: original | enhanced for all images, with metrics and treatment under each pair (plt, saved as PNG).
   - Report / justification (20 % of the grade): for each threshold, show the gap in the measured values. Example: noise on clean images is 24-81, on noisy images 450-1043, so 200 sits in the gap. Sharpness: clean 398-1906, blurry 2-140, so 200 sits in the gap.
   - Notebook in the lab style that checks each function on a tiny array first (as in Mini Project 1).

8. **Optional:** all 18 images come from scikit-image samples. Replace 3-4 of them with your own phone photos (a dark room, a shaky photo, a high-ISO night photo) so the dataset is clearly "custom curated".
