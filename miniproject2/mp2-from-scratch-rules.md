# Mini Project 2: from-scratch rules (paste this into Claude Code)

The instructor rejected Sobel and ready-made functions in Mini Project 1. Mini Project 2 follows the same rule: every algorithm is written by hand, in the same style as `120230129-mini-1st-project.ipynb` and `tutorial.md` (Labs 4 and 5).

## Libraries are allowed only for

- `ski.io.imread` / `ski.io.imsave`: read and save image files
- `os`: list the input folder and create the output folder
- `np.zeros`: empty canvases that loops fill in
- `math.exp` / `math.pi`: only to compute the Gaussian kernel values
- `plt`: display, and the benchmark gallery figure
- `time`: timing
- Optional: a library version AFTER the manual one, labelled "comparison only", never used in the pipeline

## Must be written by hand (loops, `+ - * /`, `if`, indexing)

| Piece | Write it as | Do NOT use |
| --- | --- | --- |
| RGB to gray | `0.299*R + 0.587*G + 0.114*B` per pixel | `ski.color.rgb2gray`, `cv2.cvtColor` |
| Histogram | loop that counts 256 bins | `np.histogram`, `np.bincount` |
| Percentile (p5, p95) | walk the cumulative histogram until count >= p% of pixels | `np.percentile`, `np.quantile` |
| Mean / median | sum loop / from cumulative histogram | `np.mean`, `np.median` |
| Variance | `sum((x - mean)^2) / N` with a loop | `np.var`, `np.std` |
| Padding | copy image into a bigger `np.zeros` canvas, replicate edges | `np.pad` |
| 3x3 median filter | collect 9 values, own insertion sort, take index 4 | `np.median`, `ski.filters.median`, `cv2.medianBlur`, `scipy.ndimage` |
| Laplacian | own 3x3 kernel `[[0,1,0],[1,-4,1],[0,1,0]]` + own correlation loop | `cv2.Laplacian`, `ski.filters.laplace`, `convolve` |
| Gaussian blur | build kernel from the formula, normalise by its sum, own correlation loop | `cv2.GaussianBlur`, `ski.filters.gaussian` |
| Contrast stretching | `(x - p5) * 255 / (p95 - p5)`, clamp with `if` | `ski.exposure.rescale_intensity` |
| Histogram equalization | own histogram, own CDF, lookup table | `cv2.equalizeHist`, `ski.exposure.equalize_hist` |
| Gamma (for dark/bright) | `255 * (x/255) ** gamma` per pixel | `ski.exposure.adjust_gamma` |
| Unsharp mask | `out = img + k * (img - gaussian(img))`, clamp with `if` | `ski.filters.unsharp_mask` |
| Clamp / abs / min / max | `if` statements, like MP1 | `np.clip`, `abs`, `np.abs`, `min`, `max` |

## Keep it fast enough

Pure Python loops are slow. Resize every image to at most 512 px on its longest side with the hand-written bilinear resize from MP1 before processing. A 3x3 loop on 512x512 is about 260k pixels, a few seconds per pass. Print the time per image.

## Deliverables still required by the brief

1. `main.py` that takes an input folder and an output folder: `python main.py input_images output_images`
2. Three modules inside it: diagnosis (4 metrics), controller (thresholds, denoise before sharpen), treatment
3. 15-20 images: perfect, very dark, very bright, low contrast, noisy (salt-and-pepper and Gaussian), blurry, and 3-4 with two or more defects
4. Benchmark gallery: original | enhanced, with the metrics and the chosen treatments written under each pair
5. A metrics table (CSV) before and after for every image
6. A notebook in the lab style that checks each function on a tiny array first (like MP1), then shows the gallery and the written justification of each threshold
