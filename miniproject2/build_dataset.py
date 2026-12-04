"""
Mini Project 2: builds the 19 test images in dataset/.

    python build_dataset.py

This script only makes test images. It is not part of the enhancement
pipeline (that is main.py).

- 5 clean photos, copied as they are
- 7 copies with one defect and 4 copies with two defects, added here by hand
- 3 real photos that already have a defect

The clean and real photos are read from the source/ folder. The degradations
follow the same rule as main.py: loops, + - * /, if and indexing. Even the
random numbers for the noise are made by hand.
"""

import os

import numpy as np
import skimage as ski

from main import apply_table, clamp, for_each_channel, gamma_correction, gaussian_blur

SOURCE_DIR = "source"
DATASET_DIR = "dataset"

seed = 429          # start value of the random numbers: same dataset every run


# ----------------------------------------------------------------------------
# Random numbers
# ----------------------------------------------------------------------------
def random_number():
    """A number between 0 and 1 from a linear congruential generator."""
    global seed
    seed = (1103515245 * seed + 12345) % 2147483648
    return seed / 2147483648


def random_normal():
    """About normal with mean 0 and standard deviation 1: twelve random numbers added up, minus 6."""
    total = 0.0
    for n in range(12):
        total = total + random_number()
    return total - 6


# ----------------------------------------------------------------------------
# Degradations
# ----------------------------------------------------------------------------
def scale_values(image, factor, offset):
    """out = factor * x + offset for every value (dark, low contrast)."""
    table = np.zeros(256, dtype=np.uint8)
    for v in range(256):
        table[v] = clamp(factor * v + offset)
    return apply_table(image, table)


def add_salt_pepper(image, density):
    """Turn a share of the pixels pure black (pepper) or pure white (salt)."""
    height, width = image.shape[0], image.shape[1]
    noisy = np.zeros(image.shape, dtype=np.uint8)
    for i in range(height):
        for j in range(width):
            r = random_number()
            if r < density / 2:
                noisy[i, j] = 0            # pepper
            elif r > 1 - density / 2:
                noisy[i, j] = 255          # salt
            else:
                noisy[i, j] = image[i, j]
    return noisy


def add_gaussian_noise_channel(channel, sigma):
    height, width = channel.shape
    noisy = np.zeros((height, width), dtype=np.uint8)
    for i in range(height):
        for j in range(width):
            noisy[i, j] = clamp(float(channel[i, j]) + sigma * random_normal())
    return noisy


def add_gaussian_noise(image, sigma):
    """Add random noise with standard deviation sigma to every value."""
    return for_each_channel(image, lambda channel: add_gaussian_noise_channel(channel, sigma))


def blur_image(image, size, sigma):
    """Out-of-focus blur: Gaussian smoothing with a big kernel."""
    return for_each_channel(image, lambda channel: gaussian_blur(channel, size, sigma))


# ----------------------------------------------------------------------------
# The dataset
# ----------------------------------------------------------------------------
def build_dataset(astronaut, camera, coffee, cat, coins, moon, cell, clock):
    """Returns a list of (file name, image, clean image or None)."""
    dataset = []

    # clean images: the pipeline should leave these alone
    dataset.append(("01_clean_astronaut.png", astronaut, None))
    dataset.append(("02_clean_camera.png", camera, None))
    dataset.append(("03_clean_coffee.png", coffee, None))
    dataset.append(("04_clean_cat.png", cat, None))
    dataset.append(("05_clean_coins.png", coins, None))

    # one defect
    dataset.append(("06_dark_astronaut.png", scale_values(astronaut, 0.3, 0), astronaut))
    dataset.append(("07_verydark_coffee.png", gamma_correction(coffee, 2.5), coffee))
    dataset.append(("08_verybright_camera.png", gamma_correction(camera, 0.35), camera))
    dataset.append(("09_lowcontrast_coffee.png", scale_values(coffee, 0.3, 90), coffee))
    dataset.append(("10_saltpepper_cat.png", add_salt_pepper(cat, 0.06), cat))
    dataset.append(("11_gaussnoise_coins.png", add_gaussian_noise(coins, 20), coins))
    dataset.append(("12_blur_camera.png", blur_image(camera, 9, 2.0), camera))

    # two defects
    dataset.append(("13_blur_saltpepper_coffee.png", add_salt_pepper(blur_image(coffee, 9, 2.0), 0.06), coffee))
    dataset.append(("14_dark_gaussnoise_cat.png", add_gaussian_noise(scale_values(cat, 0.35, 0), 8), cat))
    dataset.append(("15_lowcontrast_blur_coins.png", scale_values(blur_image(coins, 9, 2.0), 0.3, 90), coins))

    # real photos that already have a defect
    dataset.append(("16_real_moon_lowcontrast.png", moon, None))
    dataset.append(("17_real_cell_dark.png", cell, None))
    dataset.append(("18_real_clock_motionblur.png", clock, None))

    # dark + salt-and-pepper: the white dots hide how dark and flat the image is
    dataset.append(("19_dark_saltpepper_astronaut.png", add_salt_pepper(scale_values(astronaut, 0.3, 0), 0.12), astronaut))
    return dataset


def load_sources():
    """The 5 clean photos and the 3 real photos, in the order build_dataset expects."""
    sources = []
    for name in ["astronaut", "camera", "coffee", "cat", "coins", "moon", "cell", "clock"]:
        sources.append(ski.io.imread(os.path.join(SOURCE_DIR, name + ".png")))
    return sources


def main():
    global seed
    seed = 429
    astronaut, camera, coffee, cat, coins, moon, cell, clock = load_sources()
    dataset = build_dataset(astronaut, camera, coffee, cat, coins, moon, cell, clock)

    os.makedirs(DATASET_DIR, exist_ok=True)
    for name, image, clean in dataset:
        ski.io.imsave(os.path.join(DATASET_DIR, name), image, check_contrast=False)
        print(f"{name:42s} {image.shape}")
    print(f"{len(dataset)} images written to {DATASET_DIR}/")


if __name__ == "__main__":
    main()
