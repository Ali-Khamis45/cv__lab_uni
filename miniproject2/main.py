"""
Mini Project 2: The Automated Image Enhancement System
CSE 429 Computer Vision
Name: Ali Mohammed Abdelmgeed      ID: 120230129

Usage:
    python main.py input_dir output_dir

For every image in input_dir the script
    1. measures 4 metrics (contrast, exposure, noise, sharpness)   -> diagnosis module
    2. decides what is wrong with if/else thresholds                -> controller
    3. applies the treatments in a safe order                       -> treatment module
       (salt-and-pepper, contrast / exposure, other noise, sharpening)
    4. saves the enhanced image and two metrics tables (results.csv, steps.csv) in output_dir

Everything is written by hand with loops, + - * / and if statements.
Libraries are only used to read and save image files (ski.io), list folders
(os), make empty arrays (np.zeros), compute the Gaussian kernel values
(math.exp, math.pi) and measure time.
"""

import math
import os
import sys
import time

import numpy as np
import skimage as ski


# ----------------------------------------------------------------------------
# Thresholds (chosen from the metrics measured on the dataset, see REPORT.md)
# ----------------------------------------------------------------------------
CONTRAST_LOW = 90          # p95 - p5 below this            -> low contrast
EXPOSURE_DARK = 62         # mean below this                -> under-exposed
EXPOSURE_BRIGHT = 177      # mean above this                -> over-exposed
NOISE_HIGH = 300           # noise metric above this        -> noisy
IMPULSE_MIN = 0.02         # more than 2 % impulse pixels   -> salt-and-pepper noise
SHARPNESS_LOW = 500        # normalised sharpness below this -> blurry
SHARPNESS_VERY_LOW = 50    # normalised sharpness below this -> very blurry

# Treatment settings
STRETCH_LOW = 1            # percentiles that the stretch sends to 0 and 255
STRETCH_HIGH = 99
TARGET_MEAN = 115          # brightness the gamma correction aims for
GAMMA_MIN = 0.4            # strongest brightening allowed
GAMMA_MAX = 2.5            # strongest darkening allowed


# ============================================================================
# Basic tools
# ============================================================================
def absolute(d):
    if d < 0:
        return -d
    return d


def clamp(value):
    """Round to the nearest whole number and keep it inside 0..255."""
    if value < 0:
        return 0
    value = int(value + 0.5)
    if value > 255:
        return 255
    return value


def get_channel(image, k):
    """Copy one colour channel into its own 2D array."""
    height, width = image.shape[0], image.shape[1]
    channel = np.zeros((height, width), dtype=np.uint8)
    for i in range(height):
        for j in range(width):
            channel[i, j] = image[i, j, k]
    return channel


def for_each_channel(image, function):
    """Run a one-channel function on a gray image, or on R, G and B in turn."""
    if len(image.shape) == 2:
        return function(image)
    channels = image.shape[2]
    for k in range(channels):
        result = function(get_channel(image, k))
        height, width = result.shape           # size of the result, not of the input
        if k == 0:
            out = np.zeros((height, width, channels), dtype=np.uint8)
        for i in range(height):
            for j in range(width):
                out[i, j, k] = result[i, j]
    return out


def to_gray(image):
    """Gray value of every pixel: 0.299 R + 0.587 G + 0.114 B."""
    if len(image.shape) == 2:
        return image
    height, width = image.shape[0], image.shape[1]
    gray = np.zeros((height, width), dtype=np.uint8)
    for i in range(height):
        for j in range(width):
            red = int(image[i, j, 0])
            green = int(image[i, j, 1])
            blue = int(image[i, j, 2])
            gray[i, j] = clamp(0.299 * red + 0.587 * green + 0.114 * blue)
    return gray


# ============================================================================
# Histogram and statistics
# ============================================================================
def histogram(gray):
    """Count how many pixels have each value 0..255."""
    counts = np.zeros(256)
    height, width = gray.shape
    for i in range(height):
        for j in range(width):
            counts[gray[i, j]] += 1
    return counts


def cumulative(counts):
    """Running total of the histogram (the CDF, not divided by N)."""
    cdf = np.zeros(256)
    total = 0
    for v in range(256):
        total = total + counts[v]
        cdf[v] = total
    return cdf


def percentile(gray, p):
    """Smallest gray value that has at least p % of the pixels at or below it."""
    cdf = cumulative(histogram(gray))
    needed = p / 100 * cdf[255]
    for v in range(256):
        if cdf[v] >= needed:
            return v
    return 255


def mean_value(array):
    """Sum of all values divided by how many there are."""
    height, width = array.shape
    total = 0.0
    for i in range(height):
        for j in range(width):
            total = total + float(array[i, j])
    return total / (height * width)


def variance(array):
    """sum((x - mean)^2) / N"""
    height, width = array.shape
    mean = mean_value(array)
    total = 0.0
    for i in range(height):
        for j in range(width):
            d = float(array[i, j]) - mean
            total = total + d * d
    return total / (height * width)


# ============================================================================
# Spatial filters
# ============================================================================
def pad_image(channel, pad):
    """Bigger copy of the image; the border pixels are repeated outwards."""
    height, width = channel.shape
    padded = np.zeros((height + 2 * pad, width + 2 * pad))
    for i in range(height + 2 * pad):
        for j in range(width + 2 * pad):
            # the pixel of the original image this position copies
            row = i - pad
            if row < 0:
                row = 0
            if row > height - 1:
                row = height - 1
            col = j - pad
            if col < 0:
                col = 0
            if col > width - 1:
                col = width - 1
            padded[i, j] = channel[row, col]
    return padded


def insertion_sort(values):
    """Sort a short list from small to large, in place."""
    for a in range(1, len(values)):
        current = values[a]
        b = a - 1
        while b >= 0 and values[b] > current:
            values[b + 1] = values[b]      # move the bigger value one step right
            b = b - 1
        values[b + 1] = current
    return values


def median_filter(channel):
    """3x3 median filter: sort the 9 values around each pixel, keep the middle one."""
    height, width = channel.shape
    padded = pad_image(channel, 1)
    out = np.zeros((height, width), dtype=np.uint8)
    for i in range(height):
        for j in range(width):
            window = [0] * 9
            n = 0
            for a in range(3):
                for b in range(3):
                    window[n] = padded[i + a, j + b]
                    n = n + 1
            insertion_sort(window)
            out[i, j] = window[4]
    return out


def correlate(channel, kernel):
    """Slide the kernel over the image; each output is the weighted sum under it."""
    height, width = channel.shape
    size = kernel.shape[0]
    padded = pad_image(channel, size // 2)
    out = np.zeros((height, width))
    for i in range(height):
        for j in range(width):
            total = 0.0
            for a in range(size):
                for b in range(size):
                    total = total + padded[i + a, j + b] * kernel[a, b]
            out[i, j] = total
    return out


def laplacian_kernel():
    """[[0, 1, 0], [1, -4, 1], [0, 1, 0]]"""
    kernel = np.zeros((3, 3))
    kernel[0, 1] = 1
    kernel[1, 0] = 1
    kernel[1, 2] = 1
    kernel[2, 1] = 1
    kernel[1, 1] = -4
    return kernel


def gaussian_kernel(size, sigma):
    """G(x, y) = exp(-(x^2 + y^2) / (2 sigma^2)) / (2 pi sigma^2), then divided by its sum."""
    kernel = np.zeros((size, size))
    middle = size // 2
    total = 0.0
    for a in range(size):
        for b in range(size):
            x = b - middle
            y = a - middle
            kernel[a, b] = math.exp(-(x * x + y * y) / (2 * sigma * sigma)) / (2 * math.pi * sigma * sigma)
            total = total + kernel[a, b]
    for a in range(size):
        for b in range(size):
            kernel[a, b] = kernel[a, b] / total      # weights now add up to 1
    return kernel


# ============================================================================
# Module 1: diagnosis (each metric is one number)
# ============================================================================
def contrast_metric(gray):
    """95th percentile minus 5th percentile."""
    return percentile(gray, 95) - percentile(gray, 5)


def exposure_metric(gray):
    """Mean pixel value."""
    return mean_value(gray)


def noise_metric(gray):
    """Variance of (image - its 3x3 median filtered version)."""
    height, width = gray.shape
    filtered = median_filter(gray)
    difference = np.zeros((height, width))
    for i in range(height):
        for j in range(width):
            difference[i, j] = float(gray[i, j]) - float(filtered[i, j])
    return variance(difference)


def sharpness_metric(gray):
    """Variance of the Laplacian."""
    return variance(correlate(gray, laplacian_kernel()))


def impulse_fraction(gray):
    """Share of pixels that are pure black or white AND far from their 3x3 median.

    Only used to pick the filter: these pixels are salt-and-pepper dots.
    """
    height, width = gray.shape
    filtered = median_filter(gray)
    count = 0
    for i in range(height):
        for j in range(width):
            value = int(gray[i, j])
            if value <= 2 or value >= 253:
                if absolute(value - int(filtered[i, j])) > 40:
                    count = count + 1
    return count / (height * width)


def measure(image):
    """The four metrics of an image."""
    gray = to_gray(image)
    metrics = {}
    metrics["contrast"] = contrast_metric(gray)
    metrics["exposure"] = exposure_metric(gray)
    metrics["noise"] = noise_metric(gray)
    metrics["sharpness"] = sharpness_metric(gray)
    return metrics


# ============================================================================
# Module 3: treatment
# ============================================================================
def apply_table(image, table):
    """Replace every value v of the image by table[v] (lookup table, like Lab 4)."""
    if len(image.shape) == 2:
        height, width = image.shape
        out = np.zeros((height, width), dtype=np.uint8)
        for i in range(height):
            for j in range(width):
                out[i, j] = table[image[i, j]]
        return out
    height, width, channels = image.shape
    out = np.zeros((height, width, channels), dtype=np.uint8)
    for i in range(height):
        for j in range(width):
            for k in range(channels):
                out[i, j, k] = table[image[i, j, k]]
    return out


def contrast_stretch(image):
    """out = (x - low) * 255 / (high - low), kept inside 0..255.

    low and high are the 1st and 99th percentiles, so only the 2 % most
    extreme pixels are cut off.
    """
    gray = to_gray(image)
    low = percentile(gray, STRETCH_LOW)
    high = percentile(gray, STRETCH_HIGH)
    table = np.zeros(256, dtype=np.uint8)
    for v in range(256):
        if high > low:
            table[v] = clamp((v - low) * 255 / (high - low))
        else:
            table[v] = v                 # flat image: nothing to stretch
    return apply_table(image, table)


def mean_after_gamma(counts, gamma):
    """Mean the image would have after gamma correction, from its histogram."""
    total = 0.0
    pixels = 0.0
    for v in range(256):
        total = total + counts[v] * 255 * (v / 255) ** gamma
        pixels = pixels + counts[v]
    return total / pixels


def choose_gamma(gray):
    """Find the gamma that brings the mean to TARGET_MEAN by halving the interval."""
    counts = histogram(gray)
    low = GAMMA_MIN
    high = GAMMA_MAX
    for step in range(20):
        middle = (low + high) / 2
        if mean_after_gamma(counts, middle) > TARGET_MEAN:
            low = middle             # still too bright: a bigger gamma darkens more
        else:
            high = middle
    return (low + high) / 2


def gamma_correction(image, gamma):
    """out = 255 * (x / 255) ^ gamma. gamma < 1 brightens, gamma > 1 darkens."""
    table = np.zeros(256, dtype=np.uint8)
    for v in range(256):
        table[v] = clamp(255 * (v / 255) ** gamma)
    return apply_table(image, table)


def histogram_equalization(image):
    """Histogram -> CDF -> lookup table s = 255 * CDF(v) / N."""
    counts = histogram(to_gray(image))
    cdf = cumulative(counts)
    table = np.zeros(256, dtype=np.uint8)
    for v in range(256):
        table[v] = clamp(255 * cdf[v] / cdf[255])
    return apply_table(image, table)


def median_denoise(image):
    """3x3 median filter on every channel: removes salt-and-pepper dots."""
    return for_each_channel(image, median_filter)


def gaussian_blur(channel, size, sigma):
    """Gaussian smoothing of one channel."""
    height, width = channel.shape
    blurred = correlate(channel, gaussian_kernel(size, sigma))
    out = np.zeros((height, width), dtype=np.uint8)
    for i in range(height):
        for j in range(width):
            out[i, j] = clamp(blurred[i, j])
    return out


def gaussian_denoise(image):
    """5x5 Gaussian smoothing (sigma 1) on every channel: reduces general noise."""
    return for_each_channel(image, lambda channel: gaussian_blur(channel, 5, 1.0))


def unsharp_channel(channel, size, sigma, amount):
    """out = img + amount * (img - gaussian(img))"""
    height, width = channel.shape
    blurred = correlate(channel, gaussian_kernel(size, sigma))
    out = np.zeros((height, width), dtype=np.uint8)
    for i in range(height):
        for j in range(width):
            value = float(channel[i, j])
            out[i, j] = clamp(value + amount * (value - blurred[i, j]))
    return out


def unsharp_mask(image, size, sigma, amount):
    """Unsharp masking on every channel."""
    return for_each_channel(image, lambda channel: unsharp_channel(channel, size, sigma, amount))


# ============================================================================
# Module 2: controller (the prescription logic)
# ============================================================================
def normalised_sharpness(metrics):
    """Sharpness as it would be if the image used the full range of values.

    A stretch multiplies every value by a gain, and the variance of the
    Laplacian by gain squared. Dividing by the contrast squared takes that
    out again: sharpness * (255 / contrast)^2.
    """
    if metrics["contrast"] == 0:
        return 0.0
    gain = 255 / metrics["contrast"]
    return metrics["sharpness"] * gain * gain


def enhance(image):
    """Diagnose one image and treat it.

    Order: 1. salt-and-pepper noise   2. contrast and exposure
           3. other noise             4. sharpening
    The metrics are measured again after every fix, because each fix changes
    the numbers the next decision uses.
    Returns the enhanced image, the history (step name and metrics after each
    step, starting with the original), the diagnosis and the impulse fraction
    of the original image.
    """
    metrics = measure(image)
    history = [["original", metrics]]
    diagnosis = []
    result = image
    impulses = impulse_fraction(to_gray(image))

    # ---- 1. salt-and-pepper noise ------------------------------------------
    # first, because black and white dots push p5 to 0 and p95 to 255 and
    # would hide a contrast or exposure problem
    if impulses > IMPULSE_MIN:
        diagnosis.append("salt-and-pepper noise")
        result = median_denoise(result)
        metrics = measure(result)
        history.append(["median 3x3", metrics])

    # ---- 2. contrast and exposure ------------------------------------------
    if metrics["contrast"] < CONTRAST_LOW:
        diagnosis.append("low contrast")
        result = contrast_stretch(result)
        metrics = measure(result)
        history.append(["contrast stretch", metrics])

    if metrics["exposure"] < EXPOSURE_DARK or metrics["exposure"] > EXPOSURE_BRIGHT:
        if metrics["exposure"] < EXPOSURE_DARK:
            diagnosis.append("too dark")
        else:
            diagnosis.append("too bright")
        gamma = choose_gamma(to_gray(result))
        result = gamma_correction(result, gamma)
        metrics = measure(result)
        history.append(["gamma " + f"{gamma:.2f}", metrics])
        # last resort: gamma was not enough, so spread the histogram itself
        if metrics["exposure"] < EXPOSURE_DARK or metrics["exposure"] > EXPOSURE_BRIGHT:
            result = histogram_equalization(result)
            metrics = measure(result)
            history.append(["histogram equalization", metrics])

    # ---- 3. other noise (always before sharpening) --------------------------
    # measured after the contrast fix, so the noise is judged at its real size
    if metrics["noise"] > NOISE_HIGH:
        diagnosis.append("noise")
        result = gaussian_denoise(result)
        metrics = measure(result)
        history.append(["gaussian 5x5", metrics])

    # ---- 4. blur -------------------------------------------------------------
    # only if the image is not noisy any more: sharpening makes noise stronger
    sharpness = normalised_sharpness(metrics)
    if sharpness < SHARPNESS_LOW and metrics["noise"] <= NOISE_HIGH:
        if sharpness < SHARPNESS_VERY_LOW:
            diagnosis.append("very blurry")
            result = unsharp_mask(result, 9, 2.0, 1.5)
            metrics = measure(result)
            history.append(["strong unsharp mask", metrics])
        else:
            diagnosis.append("soft")
            result = unsharp_mask(result, 5, 1.0, 0.7)
            metrics = measure(result)
            history.append(["light unsharp mask", metrics])

    if len(diagnosis) == 0:
        diagnosis.append("good")
    return result, history, diagnosis, impulses


def join_words(words, separator):
    text = ""
    for n in range(len(words)):
        if n > 0:
            text = text + separator
        text = text + words[n]
    return text


def treatment_text(history):
    """The steps that were applied, as one line of text."""
    if len(history) == 1:
        return "none"
    names = []
    for n in range(1, len(history)):
        names.append(history[n][0])
    return join_words(names, " -> ")


def print_history(name, history):
    """One line per step: the four metrics before, between and after the fixes.

    The last column is the normalised sharpness the controller compares with
    its threshold.
    """
    for n in range(len(history)):
        step, metrics = history[n]
        label = ""
        if n == 0:
            label = name
        print(f"{label:34s} {step:24s} {metrics['contrast']:8.0f} {metrics['exposure']:8.1f} "
              f"{metrics['noise']:8.1f} {metrics['sharpness']:9.1f} {normalised_sharpness(metrics):10.1f}")


# ============================================================================
# Running the pipeline on a folder
# ============================================================================
def is_image_file(name):
    extension = os.path.splitext(name)[1].lower()
    return extension in [".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"]


def load_image(path):
    """Read an image as uint8, gray (H, W) or colour (H, W, 3)."""
    image = ski.io.imread(path)
    if len(image.shape) == 3 and image.shape[2] == 4:      # drop the alpha channel
        height, width = image.shape[0], image.shape[1]
        rgb = np.zeros((height, width, 3), dtype=np.uint8)
        for i in range(height):
            for j in range(width):
                for k in range(3):
                    rgb[i, j, k] = image[i, j, k]
        image = rgb
    return image


def process_folder(input_dir, output_dir):
    """Enhance every image in input_dir; save the results in output_dir.

    Two tables are written: results.csv (metrics before and after) and
    steps.csv (metrics after every step, the numbers the decisions used).
    """
    os.makedirs(output_dir, exist_ok=True)
    names = []
    for name in os.listdir(input_dir):
        if is_image_file(name):
            names.append(name)
    insertion_sort(names)

    table = open(os.path.join(output_dir, "results.csv"), "w")
    table.write("image,contrast_before,exposure_before,noise_before,sharpness_before,impulses_percent,"
                "diagnosis,treatment,"
                "contrast_after,exposure_after,noise_after,sharpness_after,seconds\n")
    steps_table = open(os.path.join(output_dir, "steps.csv"), "w")
    steps_table.write("image,step,contrast,exposure,noise,sharpness,normalised_sharpness\n")

    print(f"{'image':34s} {'step':24s} {'contrast':>8s} {'exposure':>8s} {'noise':>8s} {'sharpness':>9s} {'sharp.norm':>10s}")
    for name in names:
        start = time.time()
        image = load_image(os.path.join(input_dir, name))
        result, history, diagnosis, impulses = enhance(image)
        output_name = os.path.splitext(name)[0] + ".png"
        ski.io.imsave(os.path.join(output_dir, output_name), result, check_contrast=False)
        seconds = time.time() - start

        print_history(name, history)
        print(f"{'':34s} diagnosis: {join_words(diagnosis, ' + ')}   "
              f"(impulses {impulses * 100:.2f} %, {seconds:.0f} s)")

        before = history[0][1]
        after = history[len(history) - 1][1]
        table.write(f"{name},{before['contrast']:.0f},{before['exposure']:.1f},"
                    f"{before['noise']:.1f},{before['sharpness']:.1f},{impulses * 100:.2f},"
                    f"{join_words(diagnosis, ' + ')},{treatment_text(history)},"
                    f"{after['contrast']:.0f},{after['exposure']:.1f},"
                    f"{after['noise']:.1f},{after['sharpness']:.1f},{seconds:.0f}\n")
        for n in range(len(history)):
            step, metrics = history[n]
            steps_table.write(f"{name},{step},{metrics['contrast']:.0f},{metrics['exposure']:.1f},"
                              f"{metrics['noise']:.1f},{metrics['sharpness']:.1f},"
                              f"{normalised_sharpness(metrics):.1f}\n")
    table.close()
    steps_table.close()
    print(f"\n{len(names)} images done. Tables saved in {output_dir}: results.csv (before and after) "
          f"and steps.csv (after every step)")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python main.py input_dir output_dir")
    elif not os.path.isdir(sys.argv[1]):
        print("Input folder not found:", sys.argv[1])
    else:
        process_folder(sys.argv[1], sys.argv[2])
