# Computer Vision University Labs

This repository collects our university Computer Vision labs, study notes, and practice tasks. We are learning how images work as NumPy arrays, implementing image-processing algorithms step by step, and using the course notebooks as references for future assignments.

The project has two goals: understand the concepts and code in Labs 1-7, and write new task notebooks using the same structure and coding style.

## What we are studying

| Lab | Topics | Main skills |
| --- | --- | --- |
| [Lab 1: Python and NumPy](Lab_1.ipynb) | Variables, mutability, data types, conditions, loops, functions, array creation, indexing, arithmetic, and Boolean masks | Build the Python and array foundations needed for image processing |
| [Lab 2: Image manipulation](Lab2_CV.ipynb) | Reading and displaying images, brightness, cropping, noise, drawing, RGB channels, and OpenCV | Manipulate pixels directly and understand image shapes and data types |
| [Lab 3: Interpolation](Lab_3_CV.ipynb) | Nearest-neighbor enlargement, crop-and-zoom, block-average shrinking, and bilinear interpolation | Implement resizing algorithms using loops, slices, and weighted calculations |
| [Lab 4: Histograms](lab4_CV.ipynb) | Contrast stretching, histogram equalization, and histogram matching | Understand intensity distributions and compare manual implementations with scikit-image |
| [Lab 5: Spatial filtering](Lab_5.ipynb) | Correlation, convolution, padding, average and median filters, Laplacian sharpening, and Sobel edges | Slide a kernel over an array, check it on small numbers, and compare manual loops with SciPy and scikit-image |
| [Lab 6: SIFT features](lab_6.ipynb) | SIFT keypoints and descriptors, a smaller and rotated test image, brute-force matching, and finding an object in a larger scene | Detect and describe distinctive points, match them between images, and judge which matches are reliable |
| [Lab 7: CNNs](lab7.ipynb) | Keras layers (`Conv2D`, `MaxPooling2D`, `GlobalAveragePooling2D`, `Dense`), parameter counts, training on MNIST, and test accuracy | Build a small convolutional network, check its shapes and parameters by hand, train it, and evaluate it on unseen digits |

Our approach is to inspect the input, explain the operation, implement it, and display the result. Manual implementations make the underlying calculations visible; library comparisons help us examine the results.

## Files and guides

```text
cv__lab_uni/
├── README.md
├── Lab_1.ipynb
├── Lab2_CV.ipynb
├── Lab_3_CV.ipynb
├── lab4_CV.ipynb
├── Lab_5.ipynb
├── lab_6.ipynb
├── lab7.ipynb
├── tutorial.md
├── labs_explained.md
└── miniprojects/
    └── miniproject1cv/
        └── miniproject1/
            ├── Min Project 1.pdf
            ├── 120230129-mini-1st-project.ipynb   ← final version (hand-in)
            ├── 120230129-mini-1st-project.html    ← same notebook, opens in a browser
            ├── 120230129-mini-1st-project.zip     ← hand-in package
            ├── my_image.png                       ← input photo
            ├── resized_*.png, seams_*.png         ← output images
            ├── miniproject1ali.ipynb              ← older draft (uses Sobel, not allowed)
            └── firsttry.ipynb                     ← older draft (uses Sobel, not allowed)
miniproject2/
├── Mini Project 2.pdf                 ← the brief
├── mp2-from-scratch-rules.md          ← which library calls are allowed
├── main.py                            ← python main.py input_dir output_dir
├── 120230129-mini-2nd-project.ipynb   ← lab-style notebook (same functions, tested on 5x5 arrays)
├── REPORT.md                          ← metrics, thresholds, order, failure cases
├── source/                            ← clean and real source photos
├── build_dataset.py                   ← makes the test images (not part of the pipeline)
├── dataset/                           ← the 19 test images
├── output/                            ← enhanced images, results.csv, steps.csv, gallery.png
├── gallery.png, gallery/              ← original beside enhanced
└── 120230129-mini-2nd-project.zip     ← hand-in package
```

- **[labs_explained.md](labs_explained.md)** explains the seven labs in detail, including code, worked calculations, important corrections, and revision questions. Use it to study what the notebooks are doing and why.
- **[tutorial.md](tutorial.md)** is our `tutorial_2.0` style guide for writing new tasks and projects. It covers:
  - the rules every lab follows;
  - the cell-by-cell layout of each lab;
  - how to write markdown and code cells (headings, naming, comments, displaying results);
  - every lab algorithm written in the lab style with its known mistakes fixed;
  - fill-in templates and a checklist.
- **[miniprojects/](miniprojects/)** holds one folder per mini project, with the brief and our notebook. [Mini Project 1](miniprojects/miniproject1cv/miniproject1/) is seam carving: shrink an image to half its width or height by removing low-energy seams, with the energy `|∂I/∂x| + |∂I/∂y|` computed without library functions. The instructor asked for everything to be built from scratch: no filters (Sobel is not allowed) and no ready-made functions. The final notebook, [120230129-mini-1st-project.ipynb](miniprojects/miniproject1cv/miniproject1/120230129-mini-1st-project.ipynb), writes the energy equation directly with pixel differences and does every step with loops. Each step is checked on a small array first, then the full image is reduced, and the notebook ends with observations.
- **[miniproject2/](miniproject2/)** is Mini Project 2, the Automated Image Enhancement System. It measures four metrics on an image (contrast, exposure, noise, sharpness), decides with thresholds what is wrong, and applies median filtering, contrast stretching, gamma correction, Gaussian filtering and unsharp masking in a safe order. Everything is written by hand with loops, following [mp2-from-scratch-rules.md](miniproject2/mp2-from-scratch-rules.md). Start with [REPORT.md](miniproject2/REPORT.md).

The original notebooks are course references. The guides identify mistakes and assumptions in those examples; they do not mean that every issue has been fixed in the original notebooks.

## How to work through the project

1. Start with **Lab 1**, then continue through Labs 2, 3, 4, 5, 6, and 7.
2. Read the corresponding explanation in **labs_explained.md** while studying each notebook.
3. Run cells in order and inspect the arrays, image dimensions, data types, and displayed results.
4. Use **tutorial.md** before writing a new task or a project in `miniprojects/`.
5. Follow the assignment requirements and use the closest lab as the implementation and presentation reference.
6. Restart the kernel and run the completed task from top to bottom before saving it with its outputs.

## Running the notebooks

The notebooks use Python 3 with NumPy, scikit-image, Matplotlib, OpenCV, SciPy (Lab 5), and Keras (Lab 7). They contain Google Colab conventions; Lab 2 specifically uses `google.colab.patches.cv2_imshow` and `/content/` paths. Lab 6 reads `query.jpg` and `target_.jpg` from `/content/`; those images are not in this repository, so add your own before running it. Lab 7 installs Keras with `pip`, selects the JAX backend, and downloads the MNIST dataset (about 11 MB) the first time it runs.

### Google Colab

Open a lab notebook in Google Colab by uploading it or selecting this repository through Colab's GitHub option. Run the cells in order and make sure any required image files or downloads are available in that session.

### Local Jupyter

Install the main packages in your Python environment:

```bash
python -m pip install numpy scipy scikit-image matplotlib opencv-python notebook
python -m pip install keras jax        # Lab 7 only
python -m notebook
```

Open the desired `.ipynb` file in Jupyter. These commands provide a starting environment; the repository does not currently pin package versions.

For local execution, adapt Colab-specific paths and display calls. Some cells load remote images and therefore need internet access. The saved labs also contain deprecation warnings for `ski.io.imshow`; Lab 4 demonstrates Matplotlib-based image display.

Consult the corrections in the guides if a reference cell fails or produces an unexpected result. Examples include the `widht` typo, overflow when adding to `uint8`, the duplicate bilinear function name, and the one-pixel shift in Lab 5's manual median filter, and Lab 6's match count, which counts every keypoint rather than the good matches.

## Writing future tasks

Every new task or project should look like it came from the labs. In short:

1. **Pick the closest lab:**
   - Lab 1 for Python and NumPy basics
   - Lab 2 for pixel edits
   - Lab 3 for loop-based resizing
   - Lab 4 for an algorithm compared with scikit-image
   - Lab 5 for filters and edges
   - Lab 6 for feature detection and matching
   - Lab 7 for building and training a neural network
2. **Copy its layout and template.** Use the cell-by-cell layouts in section 3 of [tutorial.md](tutorial.md) and the templates in section 7.
3. **Write the code in the lab style:** one idea per cell, the course import aliases, an inspection cell such as `image.shape`, `.copy()` before edits, a canvas with loops for algorithms, and a visible result after every step.
4. **Implement the algorithm by hand first**, using the corrected versions in section 6 of the tutorial. Add the library comparison afterwards when the task asks for it. Labs 6 and 7 rely on OpenCV and Keras for the main algorithm; there, write the small parts by hand (the matcher, the layers, the parameter counts) and check them against the library.
5. **Avoid the mistakes listed in section 8**, then restart the kernel and run everything from top to bottom.

The assignment instructions take priority over the guide.
