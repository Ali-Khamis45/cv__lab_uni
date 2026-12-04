# tutorial_2.0

## Purpose and reference notebooks

This is the guide for writing new Computer Vision tasks and projects that look like they came from the course. It describes how Labs 1-7 are built: how their cells are arranged, how their markdown and code are written, which rules they follow, and how each algorithm is coded. Copy this structure and style when making a new task.

[labs_explained.md](labs_explained.md) explains *what* the labs teach and *why* the code works. This file explains *how to write* a notebook in the same way.

Every markdown and code cell of these notebooks was read for this guide:

| Reference | Cells | Topic | What to copy from it |
| --- | --- | --- | --- |
| [Lab_1.ipynb](Lab_1.ipynb) | 92: 49 markdown, 43 code | Python variables, mutability, data types, conditions, loops, functions; NumPy creation, dtypes, indexing, arithmetic, Boolean masks | Introduce a concept in markdown, give a small example, print the result |
| [Lab2_CV.ipynb](Lab2_CV.ipynb) | 63: 24 markdown, 39 code | Reading images, brightness, cropping, noise, drawing, RGB channels, OpenCV | "To ..." sentence, one operation, display it, explain why |
| [Lab_3_CV.ipynb](Lab_3_CV.ipynb) | 22: 4 markdown, 18 code | Nearest-neighbor enlargement, zoom, block-average shrinking, bilinear interpolation | Allocate an output canvas, fill it with loops, turn it into a function, call it |
| [lab4_CV.ipynb](lab4_CV.ipynb) | 9: 4 markdown, 5 code | Contrast stretching, histogram equalization, histogram matching | Overview, **Concept:** / **The Math:**, then setup → manual → library in one cell |
| [Lab_5.ipynb](Lab_5.ipynb) | 62: 18 markdown, 44 code | Correlation, convolution, padding, average and median filters, Laplacian, Sobel | Prove a filter on a tiny array, then apply the same loop to an image, then the library |
| [lab_6.ipynb](lab_6.ipynb) | 21: 4 markdown, 17 code | SIFT keypoints and descriptors, a smaller and rotated test image, brute-force matching, matching in a larger scene | An OpenCV pipeline: load and convert, make a test image, detect, draw, match, draw, with a two-panel figure after each step |
| [lab7.ipynb](lab7.ipynb) | 17: 7 markdown, 10 code | A Keras CNN on MNIST: `Conv2D`, `MaxPooling2D`, `GlobalAveragePooling2D`, `Dense`, parameter counts, training, evaluation | Explain each layer with **Purpose** / **Configuration** / **Parameter Calculation**, then define the model, inspect it with `model.summary()`, look at the data, train, evaluate |

All 286 cells were reviewed. These observations are a style guide, not an instructor's grading rubric. When an assignment gives different instructions, the assignment wins.

## 1. The rules

These hold in every lab. Follow them in every new task.

1. **One idea per cell.** Most code cells are 1-10 lines. Do not put a whole task in one cell, and do not split a loop or function across cells.
2. **Headings live in their own markdown cell.** `#` topic, `##` part or section, `###` operation, `####` variant. Always put a space after the `#`.
3. **Imports come first**, in their own cell, using the course aliases: `np`, `ski`, `plt`.
4. **Show every result.** End the cell with `ski.io.imshow(...)`, `plt.show()`, a `print(f"...")`, or a bare expression such as `image.shape`.
5. **Inspect before you assume.** Use one-line cells such as `image.shape`, `type(image)`, `image.dtype`, or the variable itself.
6. **Copy before editing.** `newImage = image.copy()` when the original must stay unchanged.
7. **Write the algorithm yourself first.** Use loops, slices, and NumPy arithmetic. Use the library version afterwards, as a comparison.
8. **Start small.** When the operation is new, show it on a tiny array where every number can be checked by hand (Labs 1, 3, and 5).
9. **Explain the tricky step in one or two plain sentences**, right after the cell that needs it.
10. **Restart the kernel and run everything top to bottom** before saving, so the saved outputs come from the current code.

Labs 6 and 7 use a library for the main algorithm (OpenCV's SIFT, Keras training), because writing it by hand is too large for a lab. Rule 7 still applies to the parts that are small enough: the matcher in Lab 6, and the layers and parameter counts in Lab 7 (sections 6.5 and 6.6). When the instructor asks for everything from scratch, as in Mini Project 1, that instruction comes first.

## 2. How the labs build on one another

| Lab | New idea | Pattern it adds to the style |
| --- | --- | --- |
| 1 | Python and NumPy basics | Concept → tiny example → `print(f"...")` with `# Output:` comments |
| 2 | An image is a NumPy array | Read → display → operate with slices and arithmetic → display → explain |
| 3 | New pixels from old pixels | `np.zeros` canvas → nested loops → function with a separator line → call → inspect |
| 4 | Intensity distributions | Shared plot helper; setup / manual / library banners in one cell |
| 5 | Neighborhoods and kernels | Tiny 1D/2D demonstration → same loop on an image → library under `# Library` |
| 6 | Points that survive scaling and rotation | Load/convert with OpenCV → build a transformed test image → detect → draw → match → draw |
| 7 | Kernels learned from examples | Explain the layers in markdown → define the model → `model.summary()` → prepare and show the data → train → evaluate |

Choose the lab closest to your task and copy its layout. Section 3.4 has a table for choosing.

## 3. Notebook structure

### 3.1 Cell rhythm

The basic unit, repeated through every lab:

```text
[markdown]  short heading for the operation
[markdown]  one or two sentences, if needed ("To crop the image, use slicing.")
[code]      do the operation
[code]      show or inspect the result
[markdown]  why it works / what to watch for, if needed
```

The operation and its display may share one cell (Lab 2 does this often), or be separate (Lab 3 does). Separate them when the operation is longer or when checking the result is part of the lesson.

### 3.2 Opening a notebook

| Lab | First cells |
| --- | --- |
| 1 | `# python` → `## Definitions` → a markdown explanation |
| 2 | `# *Lab 2 will focus on how to read an image and manipulate it.*` (goal line) → `# SKImage` → `## Part 1` |
| 3 | Import cell → `# Nearest Neighbor Image Interpolation` |
| 4 | One markdown cell: `# Lab: <Title>`, a welcome paragraph, a numbered list of the algorithms, "Let's start by importing..." → import + helper cell |
| 5 | Import cell → `# Correlation` |
| 6 | `# SIFT (Scale-Invariant Feature Transform)` → `## Import resources and display image` → import cell |
| 7 | `# CNNs` → pip install cell → backend cell (`KERAS_BACKEND`) → `## Keras Model Architecture Explanation` |

For a new task, the safe default is: title cell, an optional italic goal line, then the import cell.

### 3.3 How each lab is laid out, cell by cell

Each `[markdown]` / `[code]` label is one notebook cell. The labels are for this guide; do not type them in the notebook.

**Lab 1: concept → example.** Explanation-heavy with many small cells.

```text
[markdown]  # python                      ← big topic
[markdown]  ## Definitions                ← section
[markdown]  2–5 lines / bullet list explaining the idea
[code]      small example + print(f"...") + "# Output: ..." comments
[markdown]  ### Integers (int)            ← one sub-topic per heading
[markdown]  *   Stores whole numbers.
[code]      example
...
[markdown]  # numpy
[markdown]  ## Install numpy  →  [code] !pip install numpy
[markdown]  ## Import library →  [code] import numpy as np
[markdown]  ### Zero Array → #### 1D → [code] → #### 2D → [code] → #### N-D → [code]
[code]      type(zeroArray)               ← one-line inspection cell
[markdown]  ## Access one row → [code] nuArray[1]
[markdown]  ## Access one element → [code] nuArray[2,1]
```

**Lab 2: operation → display → explanation.**

```text
[markdown]  # *Lab 2 will focus on how to read an image and manipulate it.*   ← goal line
[markdown]  # SKImage
[markdown]  ## Part 1
[markdown]  ### Read image
[code]      import skimage as ski
            image = ski.io.imread(r"https://...")
[code]      ski.io.imshow(image)          ← display in its own cell
[markdown]  To read gray image.           ← "To ..." lead-in sentence
[code]      read with as_gray=True
[code]      ski.io.imshow(x)
[markdown]  ### Image Manipulation
[markdown]  short explanation + "to increase brightness in the image."
[code]      operation + imshow in one cell
[markdown]  explanation of WHY (copy, channel indexing, ...)
...
[markdown]  ## Part 2
[code]      imports repeated at the start of the part
...
[markdown]  # CV2                          ← second library, same pattern
```

**Lab 3: code first, build the algorithm up.** Very little prose.

```text
[code]      import numpy as np / import skimage as ski      ← imports first
[markdown]  # Nearest Neighbor Image Interpolation
[code]      image = ski.data.astronaut(); ski.io.imshow(image)
[code]      image.shape                                      ← inspect
[code]      fixed-size demo: np.zeros(...) canvas + nested loops
[code]      ski.io.imshow(result)
[code]      def function(...) ... return
            #----------------------------------------#      ← separator
            parameters + call
[code]      result.shape
[code]      ski.io.imshow(result)
[markdown]  ## Zooming (NNeighbor)
[code]      crop + call the same function + imshow           ← apply to a new case
[markdown]  # Image Interpolation (Shrinking)
[code]      512/2                                            ← scratch calculation cell
[code]      loop version
[code]      ski.io.imshow(...)
[markdown]  # BL interpolation
[code]      single-point example with a "# Test" and expected value
[code]      full-image function
[code]      load image → [code] call with new size + imshow
```

**Lab 4: one long section per algorithm.** The most complete layout.

```text
[markdown]  # Lab: <Title>
            1-paragraph welcome/overview
            numbered list of the algorithms covered (bold names)
            "Let's start by importing our libraries and defining a helper..."
[code]      all imports + shared helper function (plot_img_and_hist)
[markdown]  ---
            ## 1. <Algorithm name>
            **Concept:** what it does and when it helps
            **The Math:** $$ LaTeX formula $$  + what the symbols mean
[code]      # ==========================================
            # 1. SETUP: <prepare input>
            # ==========================================
            ...input + plot
            # ==========================================
            # 2. MANUAL IMPLEMENTATION
            # ==========================================
            def manual_<name>(...): numbered "# 1. ..., # 2. ..." step comments
            call + plot + print checks
            # ==========================================
            # 3. SKIMAGE IMPLEMENTATION
            # ==========================================
            library call + plot
[markdown]  ---
            ## 2. <Next algorithm>
...
```

**Lab 5: numbers first, then the image.** Small numerical arrays prove the idea before it touches a picture.

```text
[code]      import numpy as np / skimage as ski / matplotlib.pyplot as plt
            from scipy.ndimage import convolve                 ← imports first
[markdown]  # Correlation
[code]      tiny impulse: zeroArray_5 = np.zeros(5); zeroArray_5[2] = 1; zeroArray_5
[markdown]  Filter
[code]      correlation_filter = np.array([...]); correlation_filter
[code]      output size = input.size - filter.size + 1 → np.zeros(...)
[code]      for i ...: out[i] = np.dot(window, filter) → out   ← final expression shows it
[markdown]  ## bigger matrix   → repeat with 7 elements
[markdown]  # Convolution      → filter[::-1], same loop
[markdown]  # Padding → ## For 1D → np.pad + same-size loop
                      → ## For 2D → np.pad + nested loop with np.sum(window * filter)
[code]      read gray image (as_gray=True) + ski.io.imshow
[markdown]  # Filter            → kernel → pad → nested loop
[code]      plt.subplots(1, 2): original | filtered            ← side-by-side result
[markdown]  # median            → noisy image → pad → np.median loop → imshow
[markdown]  # Function          → ski.filters.median(...) → imshow ← library check
[markdown]  # Laplacian 2D      → 6×6 step-edge matrix → formula loop with print(f"...")
[markdown]  # Laplacian filter  → kernel + manual loop → convolve(...)
[markdown]  # laplace on image  → convolve → image - laplacian → imshow
[code]      Sobel_x / Sobel_y → manual loop → |Gx| + |Gy| → imshow
[markdown]  # Library           → convolve with the Sobel kernels → imshow
```

**Lab 6: an OpenCV pipeline.** Library calls only, short markdown headings, a two-panel figure after each step.

```text
[markdown]  # SIFT (Scale-Invariant Feature Transform)       ← title
[markdown]  ## Import resources and display image
[code]      import cv2 / matplotlib.pyplot as plt / numpy as np / %matplotlib inline
[code]      (empty: the images were uploaded to /content/ in Colab)
[code]      cv2.imread → cvtColor BGR2RGB → cvtColor RGB2GRAY (training and scene)
            one "# Convert ..." comment above each line
[code]      test image: cv2.pyrDown twice, then num_rows, num_cols = shape[:2]
[code]      fx, plots = plt.subplots(1, 2, figsize=(20,10)): Training | Testing
[code]      getRotationMatrix2D + warpAffine + gray
[code]      same two-panel figure again                        ← show the step's effect
[markdown]  ## Detect keypoints and Create Descriptor
[code]      sift = cv2.SIFT_create()
[code]      detectAndCompute for both images + np.copy output buffers
[code]      cv2.drawKeypoints(...) without size
[code]      cv2.drawKeypoints(...) with DRAW_RICH_KEYPOINTS
[code]      two-panel figure + print keypoint counts
[markdown]  ## Matching Keypoints
[code]      bf = cv2.BFMatcher(...) → bf.match → sorted by distance
[code]      cv2.drawMatches(...)                                ← a scratch cell
[code]      drawMatches(matches[:10]) → plt.title → imshow → show → print count
[code]      same matching against the scene image
[code]      drawMatches(matches[:20]) → plt.title → imshow → show → print count
```

**Lab 7: explain the layers, then build, train, and evaluate.** All the prose comes first, in one markdown cell per layer type. The code is Keras only.

```text
[markdown]  # CNNs                                               ← title
[code]      !pip install keras keras-hub --upgrade -q
[code]      # @title  +  os.environ["KERAS_BACKEND"] = "jax"      ← before importing keras
[code]      # @title  +  %%backend cell magic (never used later)
[markdown]  ## Keras Model Architecture Explanation
            one sentence saying what the section covers
[markdown]  ### 1. `Conv2D` Layer (Convolutional Layer)
            **Purpose**: one or two sentences
            **Configuration**: bullets, `argument`: meaning (e.g., `filters=64`)
            **Parameter Calculation**: formula in backticks, then "Where:" bullets
[markdown]  ### 2. `MaxPooling2D` Layer (Pooling Layer)           ← same three bold labels
[markdown]  ### 3. `GlobalAveragePooling2D` Layer (Pooling Layer)
[markdown]  ### 4. `Dense` Layer (Fully Connected Layer)
[markdown]  ## Model Definition
[code]      import keras / from keras import layers
            inputs = keras.Input(...) → x = layers.<Layer>(...)(x) ... → model = keras.Model(...)
[code]      model.summary(line_length=80)                         ← inspect the model
[code]      mnist.load_data() → reshape → astype("float32") / 255
[code]      3 × 3 grid of random training images, then the same for test images
[code]      # Model Learning Configuration and Training
            model.compile(...) → model.fit(...)
[code]      model.evaluate(...) → print(f"Test accuracy: {test_acc:.3f}")
[code]      (empty)
```

### 3.4 Which layout to use

| The task asks you to... | Copy | Template |
| --- | --- | --- |
| Practice Python or NumPy basics | Lab 1 | concept → small example → `print` |
| Edit pixels, crop, draw, split channels | Lab 2 | Template A, Part 1 only |
| Implement a resizing or pixel-loop algorithm | Lab 3 | Template A with the function section |
| Implement an algorithm and compare with scikit-image, especially histograms | Lab 4 | Template B |
| Apply a kernel, median, Laplacian, or Sobel filter | Lab 5 | Template C |
| Detect and match features (SIFT, ORB), or find an object in a scene | Lab 6 | Template D |
| Build, train, or evaluate a neural network (CNN, image classification) | Lab 7 | Template E |
| A larger project mixing several topics | Each part from its closest lab | `## Part 1`, `## Part 2`, ... as in Lab 2 (see 3.5) |

### 3.5 Projects that combine labs

A mini project is several lab patterns in one notebook. Split it into Parts, one per step of the algorithm, and write each Part in the style of the lab it comes from. Show each step on a small array before the full image, as in Lab 5.

For example, [Mini Project 1](miniprojects/miniproject1cv/miniproject1/) (seam carving) maps onto the labs like this. Its notebook, [120230129-mini-1st-project.ipynb](miniprojects/miniproject1cv/miniproject1/120230129-mini-1st-project.ipynb), is a worked example of this section. (The older `miniproject1ali.ipynb` and `firsttry.ipynb` use the Sobel kernel, which the instructor does not allow.)

| Project requirement | Closest lab pattern |
| --- | --- |
| Energy `\|∂I/∂x\| + \|∂I/∂y\|`, no predefined functions | Write the equation itself, pixel by pixel with loops: `∂I/∂x = I(y, x+1) - I(y, x)`, `∂I/∂y = I(y+1, x) - I(y, x)`, absolute value with an `if`. **No filter of any kind (the instructor banned Sobel and every other kernel)**, no `convolve`, `ski.filters`, `np.abs`, `np.diff` or shifted-array tricks. Convert `uint8` values with `int()` before subtracting. |
| Check the energy on a tiny array | Lab 5 `matrix3` step-edge demonstration |
| Build a smaller image by copying the pixels you keep | Lab 3 canvas filled by loops (section 6.2) |
| Repeat until half the width or height | A function with a separator line and a clear call (Lab 3) |
| Show removed seams in red | Lab 2 drawing with `(255,0,0)` on a `.copy()` of the image (section 6.1) |
| Original / resized / seams figures | Lab 5 `plt.subplots` before/after cell (section 5.5) |

The brief's rules come first: here, the energy must be written by hand, images up to 800×800 must work, and both output images are required.

**Instructor's rule for Mini Project 1: build everything from scratch.** Every step of the algorithm (energy, cumulative energy, finding the minimum, removing seams, turning the image for height, drawing seams, resizing) uses only loops, `+`, `-`, `if` comparisons and indexing. No filters or kernels, and no ready-made functions such as `abs`, `min`, `argmin`, `np.abs`, `np.diff`, `np.pad`, `np.swapaxes` or `ski.transform.resize`. Libraries are only for reading/saving the image file (`ski.io`), empty canvases (`np.zeros`) and showing results (`plt`). Speed does not matter.

## 4. Writing the markdown cells

### Headings

Short, plain, and about the operation: "Read image", "Image array properties", "Draw plus sign", "Zooming (NNeighbor)", "Padding", "For 2D", "Library". Lab 4 numbers its algorithm headings (`## 1. Histogram (Contrast) Stretching`) and starts each with a `---` rule. Lab 7 numbers its layer headings and puts the code name first: ``### 2. `MaxPooling2D` Layer (Pooling Layer)``.

### Explanations

- Lead in with **"To ..."**: "To read gray image.", "To get a section of the image (crop the image).", "To create a gray noise image use rand", "To draw shapes."
- Explain the *why* after a tricky cell, in plain words. From Lab 2: "First, we copy the image to a new variable, because we don't want to change the original image..."
- Use bullet lists for definitions (Lab 1):

  ```markdown
  *   Immutable: Once the object is created, its content cannot be changed.
  *   Mutable: The content of the variable can be changed without changing the memory address.
  ```

- Put code names in backticks: `image[:,:,0]`, `.shape`, `np.pad`.
- For a Lab 4-style algorithm, use the two labeled paragraphs:

  ```markdown
  **Concept:** <what it does and when it helps>

  **The Math:**
  $$I_{out} = \frac{I_{in} - I_{min}}{I_{max} - I_{min}} \times 255$$

  Where $I_{min}$ and $I_{max}$ are ...
  ```

- For a Lab 7-style layer or component, use a numbered heading with the code name in backticks, then three bold labels:

  ```markdown
  ### 1. `Conv2D` Layer (Convolutional Layer)

  **Purpose**: Applies a convolution operation to the input. ...

  **Configuration**:
  - `filters`: The number of output filters in the convolution. (e.g., `filters=64`)
  - `kernel_size`: ... (e.g., `kernel_size=3` for a 3x3 filter)

  **Parameter Calculation**:
  `num_params = (kernel_width * kernel_height * input_channels + 1) * num_filters`

  Where:
  - `kernel_width`, `kernel_height`: Dimensions of the convolution kernel.
  - `1`: Represents the bias term for each filter.
  ```

  Every argument bullet ends with an example in parentheses. A layer with nothing to learn says so in bold: "have **no trainable parameters**". Add a worked number after the formula, such as `(3 * 3 * 1 + 1) * 64 = 640`; the lab leaves that out.
- Keep it short. Lab 3, Lab 5, and Lab 6 have almost no prose; Lab 1, Lab 4, and Lab 7 have the most. Match the lab you are copying, and spell words correctly even where the original has typos.

## 5. Writing the code cells

### 5.1 Imports

| Style | Imports | Used in |
| --- | --- | --- |
| Earlier labs | `import numpy as np` / `import skimage as ski` | Labs 1-3, 5 |
| Plotting | `import matplotlib.pyplot as plt` | Labs 4, 5 |
| Direct skimage imports | `from skimage import exposure, data, io` | Lab 4 |
| Filtering library | `from scipy.ndimage import convolve` | Lab 5 |
| OpenCV in Colab | `import cv2` / `from google.colab.patches import cv2_imshow` | Lab 2 |
| OpenCV pipeline | `import cv2` / `import matplotlib.pyplot as plt` / `import numpy as np` / `%matplotlib inline` | Lab 6 |
| Keras | `import os` and `os.environ["KERAS_BACKEND"] = "jax"` in an earlier cell, then `import keras` / `from keras import layers` / `from keras.datasets import mnist` | Lab 7 |

With `import skimage as ski`, write `ski.data.camera()`, `ski.io.imread(...)`, `ski.filters.median(...)`. With the Lab 4 style, write `data.camera()`, `io.imread(...)`, `exposure.equalize_hist(...)`. Pick one style per notebook. Import only what the notebook uses; Lab 4's `color` and `urllib.request` are unused. In Lab 6, `cv2` does the loading, conversion and feature work and `plt` only displays; `%matplotlib inline` is optional in current Jupyter and Colab. Lab 7 imports each library in the cell that first needs it (`keras` with the model, `mnist` with the data, `plt` and `np` with the plots). That works, but one import cell at the top (rule 3) is clearer; only the `KERAS_BACKEND` line has to come before `import keras`.

### 5.2 Naming

The labs mix styles. Follow the lab you are copying and keep one style inside a section.

| What | Style | Examples from the labs |
| --- | --- | --- |
| Images and results (Labs 2, 3, 5) | camelCase | `image`, `newImage`, `imCamera`, `scaledImage`, `newSaltPepperImage`, `sharp_image` |
| Images and results (Lab 4) | snake_case with `img_` prefix | `img_original`, `img_low_contrast`, `img_eq_manual`, `img_eq_skimage` |
| Small demo arrays | camelCase + kind | `zeroArray`, `randomArray`, `nuArray`, `newArr` |
| Lab 5 demo arrays | `topic_` + camelCase + size | `zeroArray_5`, `correlation_newMatrix_7`, `correlation_2dFilter_5` |
| Sizes and positions | camelCase | `height`, `width`, `midHeight`, `midWidth` |
| Loop indexes | single letters | `i` rows, `j` columns, `k` channels, `c` channels in Lab 4 |
| Functions and parameters | snake_case | `nearest_neighbor_upscale`, `width_scale`, `new_width`, `manual_contrast_stretch` |
| Kernels | descriptive | `averageFilter`, `laplacian_kernel`, `Sobel_x`, `Sobel_y` |
| Images by role (Lab 6) | snake_case | `training_image`, `training_gray`, `test_image`, `test_gray`, `scene_image`, `scene_gray` |
| Feature results (Lab 6) | `<role>_keypoints`, `<role>_descriptor` | `train_keypoints`, `train_descriptor`, `test_keypoints`, `scene_descriptor` |
| OpenCV objects (Lab 6) | short | `sift`, `bf`, `matches`, `result`, `rotation_matrix` |
| Model pieces (Lab 7) | Keras convention | `inputs`, `x` (reused for every intermediate layer output), `outputs`, `model` |
| Datasets (Lab 7) | `<split>_<kind>` | `train_images`, `train_labels`, `test_images`, `test_labels` |
| Results and counters (Lab 7) | snake_case | `test_loss`, `test_acc`, `num_train_samples`, `random_train_indices`, `idx` |
| Manual vs library results | suffix | `img_eq_manual` / `img_eq_skimage`, `newImage` / `n` |
| Temporary values | short | `tempArray`, `hist`, `pdf`, `cdf`, `mapping`, `x`, `h` |

Name the library result so it is clear (`medianSkimage` rather than `n`). Do not copy the typos `widht`, `NatrureImage`, `croped_section`, `Soble_image`.

### 5.3 Layout and indentation

- Lab 3's nearest-neighbor and shrinking code, and Lab 5's 1D padding loop, use **2-space** indentation. Everything else uses **4 spaces**. Use 4 spaces in new work, and never mix the two inside one block.
- Blank lines separate the steps of a longer cell. Lab 5's plotting cell puts a blank line between each subplot's group of lines.
- A function and its call share one cell, divided by a separator line (Lab 3):

  ```python
  def nearest_neighbor_upscale(image, width_scale, height_scale):
      ...
      return scaledImageCanva
  #------------------------------------------------------------------------------------------------------------------------------------#
  width_scale = 3
  height_scale = 3
  scaledImage = nearest_neighbor_upscale(image, width_scale, height_scale)
  ```

- In Lab 4, the setup, manual, and library steps share one cell divided by banners:

  ```python
  # ==========================================
  # 2. MANUAL IMPLEMENTATION
  # ==========================================
  ```

### 5.4 Comments

| Kind | Example | From |
| --- | --- | --- |
| Expected output | `# Output: X: 10, Y: 20` | Lab 1 |
| Note on behavior | `# Note: x's address changed.` | Lab 1 |
| Section inside a cell | `# --- Immutable Example (int) ---` | Lab 1 |
| Alternative form | `# OR` | Lab 1 |
| What a slice selects | `# rows`, `# columns`, `#red line`, `# draw a square` | Lab 2 |
| Test with expected value | `# Test` … `print(bilinear_interpolation(1.5, 1.5, points))  # 2.5` | Lab 3 |
| Numbered algorithm steps | `# 1. Calculate the histogram`, `# 2. Calculate the ... (PDF)` | Lab 4 |
| One-line purpose | `# Resize the image using bilinear interpolation` | Lab 3 |
| What the next lines do | `# Load the image`, `# Convert the training image to gray scale` | Lab 6 |
| Why a step is there | `# The matches with shorter distance are the ones we want.` | Lab 6 |
| Note at the end of a line | `num_train_samples = 9 # Number of training images to display` | Lab 7 |
| Title of a whole cell | `# Model Learning Configuration and Training` | Lab 7 |
| Colab form marker | `# @title` (hides the cell's code in Colab; leave it out of new work) | Lab 7 |

Comments say what a step does or why. Do not comment every line.

### 5.5 Showing results

| Situation | How the labs show it |
| --- | --- |
| An image (Labs 2, 3, 5) | `ski.io.imshow(image)` as the last line |
| A gray float or signed result | `plt.imshow(result, cmap='gray')` |
| An array, shape, or type | A bare final expression: `image.shape`, `zeroArray_5`, `type(img)` |
| A labeled value | `print(f"2D zero array\n{zeroArray}")` |
| A loop trace (Lab 5) | `print(f"index({i}, {j}): {matrix3[i+1,j]} + ... - {4*matrix3[i,j]}")` |
| Before / after (Lab 5) | `plt.subplots(1, 2, figsize=(12, 6))` with titles and `axis('off')` |
| Image + histogram (Lab 4) | `plot_img_and_hist(image, "Title")` |
| OpenCV in Colab (Lab 2) | `cv2_imshow(img)` |
| Two images side by side (Lab 6) | `fx, plots = plt.subplots(1, 2, figsize=(20,10))`, then `plots[0].set_title(...)` and `plots[0].imshow(...)` for each panel |
| Keypoints or matches (Lab 6) | Draw with `cv2.drawKeypoints` / `cv2.drawMatches` into a variable, then `plt.title(...)`, `plt.imshow(result)`, `plt.show()` and a `print` of the count |
| A model's structure (Lab 7) | `model.summary(line_length=80)` in its own cell, right after the definition |
| Several samples with labels (Lab 7) | `plt.figure(figsize=(10, 10))`, a loop with `plt.subplot(3, 3, i + 1)`, `plt.imshow(..., cmap='gray')`, `plt.title(f"Train Label: {label}")`, `plt.axis('off')`, then `plt.suptitle(...)`, `plt.tight_layout(...)`, `plt.show()` |
| Training progress (Lab 7) | The output of `model.fit(...)`; keep it in the saved notebook |
| A final score (Lab 7) | `print(f"Test accuracy: {test_acc:.3f}")` |

`ski.io.imshow` prints a deprecation warning in recent scikit-image versions. It is the labs' display style; if it stops working, use `plt.imshow(image, cmap='gray')` in the same place.

The Lab 5 before/after cell, which is worth reusing:

```python
fig, axes = plt.subplots(1, 2, figsize=(12, 6))

axes[0].imshow(image, cmap='gray')
axes[0].set_title('Original Image')
axes[0].axis('off')

axes[1].imshow(newImage, cmap='gray')
axes[1].set_title('Filtered Image')
axes[1].axis('off')

plt.show()
```

### 5.6 Arrays, dtypes, and copies

- **Shapes.** Gray: `(height, width)`. Color: `(height, width, 3)`. Rows come first: `image[row, column, channel]`. Code that reads `image.shape[2]` only works for color images.
- **Ranges.** `uint8` images hold 0-255. `as_gray=True` and `np.random.rand` give floats in 0.0-1.0. Check `image.dtype` and `image.max()` before choosing a formula.
- **Canvases.** `np.zeros((h, w, 3), dtype=np.uint8)` for a color output (Lab 3); `np.zeros(image.shape)` (float) for filter results (Lab 5); `np.zeros_like(src)` to copy shape and dtype (Lab 4).
- **Copies.** `newImage = image` does not copy. A basic slice shares memory. Use `.copy()` before changing pixels you need to keep.
- **Overflow.** `uint8 + 50` wraps above 255. Convert, clip, and convert back. Signed results (Laplacian, Sobel) need float or signed arrays.
- **OpenCV images.** `cv2.imread` gives BGR. Convert to RGB at once with `cv2.COLOR_BGR2RGB`, and to gray from RGB with `cv2.COLOR_RGB2GRAY`. OpenCV sizes such as `warpAffine`'s output size are `(width, height)`, the reverse of `.shape`. SIFT descriptors are `float32` arrays of shape `(keypoints, 128)`.
- **Network inputs (Lab 7).** A batch of images is `(count, height, width, channels)`, so gray images need a last axis of 1: `reshape((-1, 28, 28, 1))`. Scale to `float32` in 0.0-1.0 with `astype("float32") / 255`, and prepare the test data exactly like the training data. Drop the channel axis again for `plt.imshow`: `image.reshape(28, 28)`. Labels stay as integers for `sparse_categorical_crossentropy`.
- **Casting floats to `uint8`.** `astype(np.uint8)` does not rescale 0-1 to 0-255, and values above 255 wrap. Multiply, clip, then cast.

## 6. Algorithm reference

Each algorithm below is written in the lab's style with its known mistakes fixed. The line before the code names the cells it comes from. Copy the block that matches your task. [labs_explained.md](labs_explained.md) explains each one step by step.

### 6.1 Image basics (Lab 2)

**Read, display, inspect** (Lab 2, cells 4-15)

```python
image = ski.io.imread(r"https://...")
ski.io.imshow(image)
```

```python
x = ski.io.imread(r"https://...", as_gray=True)     # gray, float 0-1
```

```python
image.shape
```

```python
image.dtype
```

**Brightness without overflow** (cells 16-21)

```python
BrightnessIncrease = image.astype(np.int32) + 50
BrightnessIncrease = np.clip(BrightnessIncrease, 0, 255).astype(np.uint8)
ski.io.imshow(BrightnessIncrease)
```

**One color channel**

```python
BrightnessIncrease = image.astype(np.int32)
BrightnessIncrease[:,:,0] += 50          # red channel
BrightnessIncrease = np.clip(BrightnessIncrease, 0, 255).astype(np.uint8)
ski.io.imshow(BrightnessIncrease)
```

**Crop** (cells 22-24)

```python
# rows
ski.io.imshow(image[100:300])
```

```python
# columns
ski.io.imshow(image[:,100:300])
```

**Noise images** (cells 25-28)

```python
mat = np.random.rand(512,512)            # gray noise
matRGB = np.random.rand(512,512,3)       # colored noise
```

**Draw a rectangle on a canvas** (cells 29-31)

```python
Canvas = np.zeros((512,512))

# draw a rectangle
x = 100
y = 200
width = 100
height = 200

Canvas[y:y+height, x:x+width] = 1
ski.io.imshow(Canvas)
```

**Colored bands and a plus sign** (cells 37-45)

```python
image = NatureImage.copy()

#red line
image[0:100] = (255,0,0)
ski.io.imshow(image)
```

```python
imCamera = ski.data.camera()
midHeight = int(imCamera.shape[0]/2)
midWidth = int(imCamera.shape[1]/2)
imCamera[midHeight-50:midHeight+50] = 0
imCamera[:,midWidth-50:midWidth+50] = 0
ski.io.imshow(imCamera)
```

**Split and recombine channels** (cells 46-53)

```python
red = NatureImage.copy()
green = NatureImage.copy()
blue = NatureImage.copy()

red[:,:,1:3] = 0

green[:,:,0] = 0
green[:,:,2] = 0

blue[:,:,0:2] = 0
```

```python
n = red + green + blue
ski.io.imshow(n)
```

**OpenCV in Colab** (cells 54-62). OpenCV stores color as **BGR**, so channel 0 is blue.

```python
img = cv2.imread(r"/content/img.png")
cv2_imshow(img)
```

### 6.2 Resizing (Lab 3)

**Fixed horizontal enlargement** (cells 3-6)

```python
scaledImageCanva = np.zeros((512,1024,3),dtype=np.uint8)
for i in range(image.shape[0]):
    for j in range(image.shape[1]):
        scaledImageCanva[i, j*2:(j*2)+2] = image[i,j]
```

**Nearest-neighbor function** (cells 7-9). Color image, positive integer scales.

```python
def nearest_neighbor_upscale(image, width_scale, height_scale):
    scaledImageCanva = np.zeros((image.shape[0]*height_scale,image.shape[1]*width_scale,image.shape[2]),dtype=np.uint8)
    for i in range(image.shape[0]):
        for j in range(image.shape[1]):
            scaledImageCanva[i*height_scale:(i*height_scale)+height_scale, j*width_scale:(j*width_scale)+width_scale] = image[i,j]
    return scaledImageCanva
#------------------------------------------------------------------------------------------------------------------------------------#
width_scale = 3
height_scale = 3
scaledImage = nearest_neighbor_upscale(image,width_scale,height_scale)
```

```python
scaledImage.shape
```

```python
ski.io.imshow(scaledImage)
```

**Zoom** (cells 10-11)

```python
cropped_section = image[0:200, 100:300]
zoomed_image = nearest_neighbor_upscale(cropped_section, 2, 2)
ski.io.imshow(zoomed_image)
```

**Shrink by block means** (cells 12-16). Halves a 512×512 color image.

```python
shrinked = np.zeros((256,256,3),dtype=np.uint8)
for i in range(shrinked.shape[0]):
    for j in range(shrinked.shape[1]):
        for k in range(shrinked.shape[2]):
            tempArray = image[i*2:(i*2)+2,j*2:(j*2)+2,k]
            shrinked[i,j,k] = tempArray.mean()
```

**Bilinear interpolation of a whole image** (cells 19-22). Renamed so it does not overwrite the single-point function of cell 18.

```python
def bilinear_resize(image, new_width, new_height):

    height, width, channels = image.shape

    resized_image = np.zeros((new_height, new_width, channels), dtype=np.uint8)

    x_scale = width / new_width
    y_scale = height / new_height

    for i in range(new_height):
        for j in range(new_width):
            x = j * x_scale
            y = i * y_scale

            x1 = int(x)
            x2 = min(x1 + 1, width - 1)
            y1 = int(y)
            y2 = min(y1 + 1, height - 1)

            x_weight = x - x1
            y_weight = y - y1

            a = image[y1, x1]
            b = image[y1, x2]
            c = image[y2, x1]
            d = image[y2, x2]

            resized_image[i, j] = (
                a * (1 - x_weight) * (1 - y_weight) +
                b * x_weight * (1 - y_weight) +
                c * (1 - x_weight) * y_weight +
                d * x_weight * y_weight
            )

    return resized_image
```

```python
new_width = 300
new_height = 200

# Resize the image using bilinear interpolation
resized_image = bilinear_resize(image, new_width, new_height)
ski.io.imshow(resized_image)
```

### 6.3 Histograms (Lab 4)

**Shared plotting helper** (cell 2), with fixed histogram bins so plots can be compared. It expects 0-255 values.

```python
# Helper function to plot an image and its histogram side-by-side
def plot_img_and_hist(image, title, bins=256):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Plot Image
    if len(image.shape) == 2:
        axes[0].imshow(image, cmap='gray', vmin=0, vmax=255)
    else:
        axes[0].imshow(image)
    axes[0].set_title(title)
    axes[0].axis('off')

    # Plot Histogram
    if len(image.shape) == 2:
        axes[1].hist(image.ravel(), bins=bins, range=(0, 256), color='black', alpha=0.7)
    else:
        colors = ['red', 'green', 'blue']
        for i, c in enumerate(colors):
            axes[1].hist(image[:, :, i].ravel(), bins=bins, range=(0, 256), color=c, alpha=0.5)

    axes[1].set_title('Histogram')
    axes[1].set_xlim([0, 256])

    plt.tight_layout()
    plt.show()
```

**Contrast stretching** (cells 3-4), with the general formula and a constant-image check.

```python
def manual_contrast_stretch(img, new_min, new_max):
    img_min = float(img.min())
    img_max = float(img.max())

    print(f"Original Min: {img_min}, Original Max: {img_max}")

    # A constant image has no range to stretch
    if img_max == img_min:
        return np.full(img.shape, new_min, dtype=np.uint8)

    # Apply the formula (float for division, then cast back to uint8)
    stretched = (img.astype(float) - img_min) / (img_max - img_min) * (new_max - new_min) + new_min
    return np.clip(stretched, new_min, new_max).astype(np.uint8)
```

Library: `exposure.rescale_intensity(img_low_contrast, out_range=(0, 255))`.

**Histogram equalization** (cells 5-6). Gray `uint8` input.

```python
def manual_histogram_equalization(img):
    # 1. Calculate the histogram
    hist, bins = np.histogram(img.flatten(), 256, [0, 256])

    # 2. Calculate the Probability Distribution Function (PDF)
    pdf = hist / img.size

    # 3. Calculate the Cumulative Distribution Function (CDF)
    cdf = pdf.cumsum()

    # 4. Multiply cdf by L-1
    cdf_m = cdf * (len(pdf) - 1)

    # 5. Convert to integers (approximate)
    map_to_s = cdf_m.astype('uint8')

    # 6. Map the original pixels to their new equalized values
    img_equalized = map_to_s[img]

    return img_equalized
```

Library: `exposure.equalize_hist(img)` returns 0-1 floats, so multiply by 255 and cast with `.astype(np.uint8)` before plotting.

**Histogram matching** (cells 7-8). RGB `uint8` source and reference; sizes may differ.

```python
def calculate_cdf(channel):
    hist, _ = np.histogram(channel.flatten(), 256, [0, 256])
    cdf = hist.cumsum()
    cdf_normalized = cdf / float(cdf.max())
    return cdf_normalized

def manual_match_histograms(src, ref):
    matched = np.zeros_like(src)

    # We must match each color channel (R, G, B) independently
    for c in range(src.shape[2]):
        src_channel = src[:, :, c]
        ref_channel = ref[:, :, c]

        # 1. Compute normalized CDFs
        src_cdf = calculate_cdf(src_channel)
        ref_cdf = calculate_cdf(ref_channel)

        # 2. Create the mapping lookup table
        mapping = np.zeros(256, dtype=np.uint8)
        for src_pixel_val in range(256):
            closest_match = np.argmin(np.abs(ref_cdf - src_cdf[src_pixel_val]))
            mapping[src_pixel_val] = closest_match

        # 3. Apply the mapping to the source channel
        matched[:, :, c] = mapping[src_channel]

    return matched
```

Library: `exposure.match_histograms(src_img, ref_img, channel_axis=-1)`.

### 6.4 Filtering (Lab 5)

**1D correlation, valid output** (cells 2-12)

```python
zeroArray_7 = np.zeros(7)
zeroArray_7[3] = 1
zeroArray_7
```

```python
correlation_filter = np.array([1,2,5,7,8])
correlation_filterSize = correlation_filter.size
correlation_filter
```

```python
correlation_newMatrixSize_7 = zeroArray_7.size - correlation_filterSize + 1
correlation_newMatrix_7 = np.zeros(correlation_newMatrixSize_7)
for i in range(correlation_newMatrixSize_7):
    correlation_newMatrix_7[i] = np.dot(zeroArray_7[i:i+correlation_filterSize], correlation_filter)
correlation_newMatrix_7          # [7, 5, 2]: the filter reversed
```

**Convolution** (cells 13-16): flip the filter, then use the same loop. In 2D, flip with `kernel[::-1, ::-1]`.

```python
convolution_filter = correlation_filter[::-1]
```

**1D padding, same-size output** (cells 17-22)

```python
paddingSize = correlation_filterSize // 2
zeroArray_5Padding = np.pad(zeroArray_5, paddingSize, mode='constant')

NewMatrix_5 = np.zeros(zeroArray_5.size)
for i in range(zeroArray_5.size):
    NewMatrix_5[i] = np.dot(zeroArray_5Padding[i:i+correlation_filterSize], correlation_filter)
NewMatrix_5
```

**The 2D filtering loop** (cells 23-27, 30-33). This one loop is the base of every Lab 5 filter. Window `[i:i+k, j:j+k]` of the padded image is centered on pixel `(i, j)`, so the output has the image's shape and the loops start at 0.

```python
averageFilter = np.ones((5,5))/25
filterSize = averageFilter.shape[0]
paddingSize = filterSize // 2
```

```python
imagePadding = np.pad(image, paddingSize, mode='constant')
newImage = np.zeros(image.shape)
for i in range(image.shape[0]):
    for j in range(image.shape[1]):
        newImage[i, j] = np.sum(imagePadding[i:i+filterSize, j:j+filterSize] * averageFilter)
```

Use `mode='edge'` or `mode='reflect'` instead of `'constant'` to stop the border darkening.

**Median filter** (cells 35-41). Same loop, `np.median` instead of the weighted sum, no crop afterwards.

```python
saltPepperPadding = np.pad(saltPepperImage, 1, mode='constant')
newSaltPepperImage = np.zeros(saltPepperImage.shape)
for i in range(saltPepperImage.shape[0]):
    for j in range(saltPepperImage.shape[1]):
        newSaltPepperImage[i, j] = np.median(saltPepperPadding[i:i+3, j:j+3])
```

```python
medianSkimage = ski.filters.median(saltPepperImage)
ski.io.imshow(medianSkimage)
```

**Laplacian by formula** (cells 43-48). Signed result, borders skipped.

```python
laplacian_image2d_second = np.zeros_like(matrix3)
for i in range(1,matrix3.shape[0]-1):
    for j in range(1,matrix3.shape[1]-1):
        print(f"index({i}, {j}): {matrix3[i+1,j]} + {matrix3[i-1,j]} + {matrix3[i,j+1]} + {matrix3[i,j-1]} - {4*matrix3[i,j]}")
        laplacian_image2d_second[i, j] = matrix3[i+1,j] + matrix3[i-1,j] + matrix3[i,j+1] + matrix3[i,j-1] - 4*matrix3[i,j]
```

`matrix3` must be a signed or float array (build it from Python integers, not `uint8`).

**Laplacian kernel and sharpening** (cells 49-56)

```python
laplacian_kernel = np.array([[0, 1, 0],
                             [1, -4, 1],
                             [0, 1, 0]])
```

```python
image_laplacian = convolve(image, laplacian_kernel)
sharp_image = image - image_laplacian          # subtract: the kernel's center is negative
plt.imshow(np.clip(sharp_image, 0, 1), cmap='gray', vmin=0, vmax=1)
```

**Sobel** (cells 57-62)

```python
Sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
Sobel_y = np.array([[1, 2, 1], [0, 0, 0], [-1, -2, -1]])
```

```python
G_X_image = np.zeros_like(image)
G_Y_image = np.zeros_like(image)

for i in range(1, image.shape[0] - 1):
    for j in range(1, image.shape[1] - 1):
        G_X_image[i, j] = np.sum(image[i - 1:i + 2, j - 1:j + 2] * Sobel_x)
        G_Y_image[i, j] = np.sum(image[i - 1:i + 2, j - 1:j + 2] * Sobel_y)

Sobel_image = np.abs(G_X_image) + np.abs(G_Y_image)
```

```python
plt.imshow(Sobel_image / Sobel_image.max(), cmap='gray')
```

**Library comparison.** `convolve(image, kernel)` gives the same interior as the manual loop for a symmetric kernel (average, Laplacian). For Sobel it flips the kernel, so the gradient signs are reversed; compare `np.abs(...)`, or use `scipy.ndimage.correlate`. Its default `mode='reflect'` also fills the border, so compare interiors.

### 6.5 Feature matching (Lab 6)

Lab 6 uses OpenCV for everything. SIFT detection is too large to write by hand in a lab, so use `cv2.SIFT_create()` and explain its stages in markdown. The matching step is short enough to write yourself first (rule 7), then compare with `cv2.BFMatcher`.

**Load and convert** (cells 3-5). Convert from BGR straight away, and name the order the image is in at that moment:

```python
# Load the image
image1 = cv2.imread('query.jpg')

# Convert the training image to RGB
training_image = cv2.cvtColor(image1, cv2.COLOR_BGR2RGB)

# Convert the training image to gray scale
training_gray = cv2.cvtColor(training_image, cv2.COLOR_RGB2GRAY)
```

`cv2.imread` returns `None` when the path is wrong, and `cvtColor` then fails with an unclear error. Check `image1.shape` in the next cell. Without your own image, `ski.data.astronaut()` is already RGB and can replace the first two steps.

**Smaller, rotated test image** (cells 6-9)

```python
# Create test image by adding Scale Invariance and Rotational Invariance
test_image = cv2.pyrDown(training_image)
num_rows, num_cols = test_image.shape[:2]

rotation_matrix = cv2.getRotationMatrix2D((num_cols/2, num_rows/2), 30, 1)
test_image = cv2.warpAffine(test_image, rotation_matrix, (num_cols, num_rows))
test_gray = cv2.cvtColor(test_image, cv2.COLOR_RGB2GRAY)
```

OpenCV sizes are `(width, height)`, the reverse of `.shape`. The lab calls `pyrDown` twice, which turns a 350 × 320 image into 88 × 80 and leaves few keypoints (67 on the astronaut crop, against 189 with one call). One call is enough to test scale.

**Detect, describe, draw** (cells 11-15)

```python
sift = cv2.SIFT_create()
train_keypoints, train_descriptor = sift.detectAndCompute(training_gray, None)
test_keypoints, test_descriptor = sift.detectAndCompute(test_gray, None)
print(f"Training keypoints: {len(train_keypoints)}, descriptor shape: {train_descriptor.shape}")
print(f"Test keypoints: {len(test_keypoints)}, descriptor shape: {test_descriptor.shape}")
```

```python
keypoints_without_size = cv2.drawKeypoints(training_image, train_keypoints, None, color=(0, 255, 0))
keypoints_with_size = cv2.drawKeypoints(training_image, train_keypoints, None, flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
```

Assign the returned image and pass `None` as the output. A cell that ends with a bare `cv2.drawKeypoints(...)` prints the whole array.

**Manual brute-force matcher.** For each descriptor in the first set, compute the Euclidean distance to every descriptor in the second set and keep the closest. `cv2.DMatch(queryIdx, trainIdx, distance)` stores the result in the form OpenCV uses, so `cv2.drawMatches` can draw it.

```python
def manual_match(query_descriptor, train_descriptor):
    matches = []
    for i in range(query_descriptor.shape[0]):
        best_j = 0
        best_distance = np.sqrt(np.sum((query_descriptor[i] - train_descriptor[0]) ** 2))
        for j in range(1, train_descriptor.shape[0]):
            distance = np.sqrt(np.sum((query_descriptor[i] - train_descriptor[j]) ** 2))
            if distance < best_distance:
                best_j = j
                best_distance = distance
        matches.append(cv2.DMatch(i, best_j, float(best_distance)))
    return matches
#------------------------------------------------------------------------------------------------------------------------------------#
manual_matches = manual_match(train_descriptor, test_descriptor)
manual_matches = sorted(manual_matches, key=lambda x: x.distance)
```

**Library matcher and comparison** (cells 17-19)

```python
# Create a Brute Force Matcher object.
bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
matches = bf.match(train_descriptor, test_descriptor)

# The matches with shorter distance are the ones we want.
matches = sorted(matches, key=lambda x: x.distance)

same = [(m.queryIdx, m.trainIdx) for m in manual_matches] == [(m.queryIdx, m.trainIdx) for m in matches]
print(f"Manual and BFMatcher give the same pairs: {same}")
```

On the astronaut crop the two give identical pairs and distances.

**Keep only reliable matches.** `bf.match` returns one match for every descriptor in the first argument, so its count is not a count of correct matches. Use a ratio test, or `crossCheck=True`:

```python
knn = bf.knnMatch(train_descriptor, test_descriptor, k=2)
good_matches = [best for best, second in knn if best.distance < 0.75 * second.distance]
print(f"All matches: {len(matches)}, after the ratio test: {len(good_matches)}")
```

**Draw matches**

```python
result = cv2.drawMatches(training_image, train_keypoints, test_gray, test_keypoints, good_matches, None, flags=2)

plt.figure(figsize=(14, 7))
plt.title('Best Matching Points')
plt.imshow(result)
plt.show()
```

Give the keypoint lists to `drawMatches` in the same order as the descriptors were given to the matcher, and pass `None` as the output image.

**Locate the object (extension, not in the lab).** Map the test image's corners into the training image, or a scene, with a homography fitted to the good matches:

```python
knn = bf.knnMatch(test_descriptor, train_descriptor, k=2)
good_matches = [best for best, second in knn if best.distance < 0.75 * second.distance]

src_points = np.float32([test_keypoints[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
dst_points = np.float32([train_keypoints[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
H, mask = cv2.findHomography(src_points, dst_points, cv2.RANSAC, 5.0)

corners = np.float32([[0, 0], [num_cols, 0], [num_cols, num_rows], [0, num_rows]]).reshape(-1, 1, 2)
found_corners = cv2.perspectiveTransform(corners, H)
outlined = cv2.polylines(training_image.copy(), [np.int32(found_corners)], True, (255, 0, 0), 2)
```

`findHomography` needs at least 4 good matches and returns `None` when it cannot fit one. Check before using `H`.

### 6.6 Convolutional neural network (Lab 7)

Lab 7 builds and trains the network with Keras only. To follow rule 7, write the layers by hand in NumPy first and check them on a tiny array; then build the real model with Keras. Training itself (backpropagation) is left to Keras.

**Setup** (cells 2-4). Choose the backend before importing Keras:

```python
import os
os.environ["KERAS_BACKEND"] = "jax"
```

```python
import keras
from keras import layers
import numpy as np
import matplotlib.pyplot as plt
```

Any installed backend works (`"jax"`, `"tensorflow"`, `"torch"`). The `!pip install keras keras-hub --upgrade -q` cell is only needed when Keras is missing or old, and `keras-hub` is not used. Leave out the lab's `%%backend` cell magic; nothing uses it.

**The layers by hand.** These follow Keras conventions: channels last, no padding, no kernel flip. Given the Keras model's weights they reproduce `model.predict`.

```python
def conv2d(image, kernels, bias):
    # image: (height, width, channels)   kernels: (k, k, channels, filters)   bias: (filters,)
    kernel_size = kernels.shape[0]
    filters = kernels.shape[3]
    out_height = image.shape[0] - kernel_size + 1
    out_width = image.shape[1] - kernel_size + 1
    output = np.zeros((out_height, out_width, filters))
    for f in range(filters):
        for i in range(out_height):
            for j in range(out_width):
                window = image[i:i+kernel_size, j:j+kernel_size, :]
                output[i, j, f] = np.sum(window * kernels[:, :, :, f]) + bias[f]
    return output
```

```python
def relu(x):
    return np.maximum(x, 0)
```

```python
def max_pooling2d(feature_map, pool_size):
    out_height = feature_map.shape[0] // pool_size
    out_width = feature_map.shape[1] // pool_size
    output = np.zeros((out_height, out_width, feature_map.shape[2]))
    for i in range(out_height):
        for j in range(out_width):
            window = feature_map[i*pool_size:(i+1)*pool_size, j*pool_size:(j+1)*pool_size, :]
            output[i, j] = window.max(axis=(0, 1))
    return output
```

```python
def global_average_pooling2d(feature_map):
    return feature_map.mean(axis=(0, 1))


def dense(x, weights, bias):
    # weights: (input_units, output_units)
    return x @ weights + bias


def softmax(z):
    e = np.exp(z - z.max())      # subtracting the max avoids overflow and does not change the result
    return e / e.sum()
```

**Small example**, in the Lab 5 way:

```python
smallImage = np.array([[1, 2, 0, 1, 3],
                       [0, 1, 2, 3, 1],
                       [1, 0, 1, 2, 2],
                       [2, 1, 0, 1, 0],
                       [1, 3, 2, 0, 1]], dtype=float)
smallKernel = np.array([[1, 0, -1],
                        [1, 0, -1],
                        [1, 0, -1]], dtype=float)

featureMap = conv2d(smallImage[:, :, np.newaxis], smallKernel[:, :, np.newaxis, np.newaxis], np.array([0.0]))
featureMap[:, :, 0]          # [[-1, -3, -3], [0, -4, 0], [1, 1, 0]]
```

```python
relu(featureMap)[:, :, 0]    # [[0, 0, 0], [0, 0, 0], [1, 1, 0]]
```

`np.newaxis` adds the channel and filter axes the function expects. A 4 × 4 map `[[1,3,2,0],[4,2,1,5],[0,1,3,2],[2,6,1,1]]` pools to `[[4, 5], [6, 3]]`, and `softmax(np.array([2.0, 1.0, 0.1]))` gives `[0.659, 0.242, 0.099]`.

**Parameter counts by hand** (cells 6-9)

```python
def conv_params(kernel_size, input_channels, filters):
    return (kernel_size * kernel_size * input_channels + 1) * filters

def dense_params(input_units, output_units):
    return (input_units + 1) * output_units
#------------------------------------------------------------------------------------------------------------------------------------#
print(f"Conv2D 1: {conv_params(3, 1, 64)}")        # 640
print(f"Conv2D 2: {conv_params(3, 64, 128)}")      # 73856
print(f"Conv2D 3: {conv_params(3, 128, 256)}")     # 295168
print(f"Dense:    {dense_params(256, 10)}")        # 2570
```

The total, 372,234, must match the last lines of `model.summary()`.

**Model definition and summary** (cells 11-12)

```python
inputs = keras.Input(shape=(28, 28, 1))
x = layers.Conv2D(filters=64, kernel_size=3, activation="relu")(inputs)
x = layers.MaxPooling2D(pool_size=2)(x)
x = layers.Conv2D(filters=128, kernel_size=3, activation="relu")(x)
x = layers.MaxPooling2D(pool_size=2)(x)
x = layers.Conv2D(filters=256, kernel_size=3, activation="relu")(x)
x = layers.GlobalAveragePooling2D()(x)
outputs = layers.Dense(10, activation="softmax")(x)
model = keras.Model(inputs=inputs, outputs=outputs)
```

```python
model.summary(line_length=80)
```

Give the input shape with `keras.Input(shape=...)`. Do not pass `input_shape=` to a layer; Keras 3 warns about it.

**Load and prepare MNIST** (cell 13). Let NumPy work out the number of images with `-1`, and print the result:

```python
from keras.datasets import mnist

(train_images, train_labels), (test_images, test_labels) = mnist.load_data()
train_images = train_images.reshape((-1, 28, 28, 1))
train_images = train_images.astype("float32") / 255
test_images = test_images.reshape((-1, 28, 28, 1))
test_images = test_images.astype("float32") / 255
print(f"Train: {train_images.shape}, {train_images.dtype}, {train_images.min()} to {train_images.max()}")
print(f"Test:  {test_images.shape}")
```

**Show random samples** (cell 14). Set a seed so the same pictures appear on every run:

```python
np.random.seed(0)

# Visualize a random subset of train images
num_train_samples = 9 # Number of training images to display
random_train_indices = np.random.choice(train_images.shape[0], num_train_samples, replace=False)

plt.figure(figsize=(10, 10))
for i, idx in enumerate(random_train_indices):
    plt.subplot(3, 3, i + 1)
    plt.imshow(train_images[idx].reshape(28, 28), cmap='gray')
    plt.title(f"Train Label: {train_labels[idx]}")
    plt.axis('off')
plt.suptitle('Random Training Images and Labels', fontsize=16)
plt.tight_layout(rect=[0, 0.03, 1, 0.95]) # Adjust layout to prevent title overlap
plt.show()
```

**Compile, train, evaluate** (cells 15-16). Keep the training output in the saved notebook:

```python
# Model Learning Configuration and Training
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)
history = model.fit(train_images, train_labels, epochs=5, batch_size=64, validation_split=0.1)
```

```python
test_loss, test_acc = model.evaluate(test_images, test_labels)
print(f"Test accuracy: {test_acc:.3f}")
```

`validation_split=0.1` is an addition to the lab: it holds back 10% of the training images and reports their accuracy after each epoch, so you can see whether the model is still improving. `history.history["accuracy"]` and `history.history["val_accuracy"]` hold the values for plotting. Integer labels go with `sparse_categorical_crossentropy`; one-hot labels need `categorical_crossentropy`.

**Predict** (extension). Keep the batch axis when predicting one image:

```python
probabilities = model.predict(test_images[0:1])        # shape (1, 10)
print(f"Predicted: {np.argmax(probabilities)}, true label: {test_labels[0]}")
```

```python
predicted_labels = np.argmax(model.predict(test_images), axis=1)
wrong = np.where(predicted_labels != test_labels)[0]
print(f"Wrong predictions: {len(wrong)} of {len(test_labels)}")
```

Showing a few of the `wrong` images with the 3 × 3 grid above is a good way to end the notebook.

## 7. Templates to fill in

Copy a template, replace each `<...>`, and delete sections you do not need.

### Template A: image task (Lab 2 / Lab 3 style)

For pixel edits, drawing, cropping, channel work, resizing, and similar tasks.

````text
[markdown]
# <Task title>

[markdown]
*This task will focus on <one-sentence goal>.*

[code]
import numpy as np
import skimage as ski

[markdown]
## Part 1

[markdown]
### Read image

[code]
image = ski.data.astronaut()
ski.io.imshow(image)

[code]
image.shape

[markdown]
### <Operation 1>

[markdown]
To <do X>, we <short explanation>.

[code]
newImage = image.copy()
# <what this line does>
newImage[<rows>, <cols>, <channel>] = <value>

[code]
ski.io.imshow(newImage)

[markdown]
<1–2 sentences: why it works / what to watch out for.>

[markdown]
### <Operation 2 as a function>

[code]
def my_operation(image, param_a, param_b):
    canvas = np.zeros((<new_h>, <new_w>, image.shape[2]), dtype=np.uint8)
    for i in range(<rows>):
        for j in range(<cols>):
            canvas[i, j] = <value computed from image>
    return canvas
#------------------------------------------------------------------------------------------------------------------------------------#
param_a = 2
param_b = 2
result = my_operation(image, param_a, param_b)

[code]
result.shape

[code]
ski.io.imshow(result)

[markdown]
## Part 2
...
````

### Template B: algorithm with library comparison (Lab 4 style)

For histogram tasks or any "implement it manually, then compare with the library" task.

````text
[markdown]
# Lab: <Title>

<1 short paragraph: what we will do and why it matters.>

We will cover:
1. **<Algorithm 1>**
2. **<Algorithm 2>**

Let's start by importing our libraries and defining a helper function to visualize our results.

[code]
import numpy as np
import matplotlib.pyplot as plt
from skimage import exposure, data, io

# Helper function to plot an image and its histogram side-by-side
def plot_img_and_hist(image, title, bins=256):
    ...   # copy from section 6.3

[markdown]
---
## 1. <Algorithm 1>

**Concept:** <what it does, when to use it>

**The Math:**
$$<formula>$$

Where <explain the symbols>.

[code]
# ==========================================
# 1. SETUP: <describe the input>
# ==========================================
img_input = data.camera()
plot_img_and_hist(img_input, "Original Image")

# ==========================================
# 2. MANUAL IMPLEMENTATION
# ==========================================
def manual_<algorithm>(img):
    # 1. <first step>
    ...
    # 2. <second step>
    ...
    return result

img_manual = manual_<algorithm>(img_input)
plot_img_and_hist(img_manual, "Manual <Algorithm>")
print(f"Min: {img_manual.min()}, Max: {img_manual.max()}")

# ==========================================
# 3. SKIMAGE IMPLEMENTATION
# ==========================================
img_skimage = exposure.<function>(img_input)
plot_img_and_hist(img_skimage, "Skimage <Algorithm>")

[markdown]
---
## 2. <Algorithm 2>
...
````

For a smaller-cell style, split the code cell at the three banners. The teaching order stays the same.

### Template C: filter task (Lab 5 style)

For blurring, noise removal, sharpening, edge detection, or any task with a kernel.

````text
[code]
import numpy as np
import skimage as ski
import matplotlib.pyplot as plt
from scipy.ndimage import convolve

[markdown]
# <Filter name>

[markdown]
## Small example

[code]
matrix = np.array([[50, 50, 50, 50],
                   [50, 50, 50, 50],
                   [100, 100, 100, 100],
                   [100, 100, 100, 100]])

[code]
kernel = np.array([[...], [...], [...]])
filterSize = kernel.shape[0]
paddingSize = filterSize // 2
kernel

[code]
matrixPadding = np.pad(matrix, paddingSize, mode='constant')
newMatrix = np.zeros(matrix.shape)
for i in range(matrix.shape[0]):
    for j in range(matrix.shape[1]):
        newMatrix[i, j] = np.sum(matrixPadding[i:i+filterSize, j:j+filterSize] * kernel)
newMatrix

[markdown]
<1–2 sentences: what the numbers show, e.g. zero in flat regions, large at the edge.>

[markdown]
## On an image

[code]
image = ski.io.imread(r"<image url>", as_gray=True)
ski.io.imshow(image)

[code]
image.shape

[code]
imagePadding = np.pad(image, paddingSize, mode='constant')
newImage = np.zeros(image.shape)
for i in range(image.shape[0]):
    for j in range(image.shape[1]):
        newImage[i, j] = np.sum(imagePadding[i:i+filterSize, j:j+filterSize] * kernel)

[code]
fig, axes = plt.subplots(1, 2, figsize=(12, 6))
... # copy the before/after cell from section 5.5

[markdown]
# Library

[code]
libraryImage = convolve(image, kernel)
plt.imshow(libraryImage, cmap='gray')
````

For a median task, replace `np.sum(window * kernel)` with `np.median(window)` and compare with `ski.filters.median`. For a non-symmetric kernel such as Sobel, compare absolute values (section 6.4).

### Template D: feature detection and matching (Lab 6 style)

For SIFT/ORB keypoints, matching two images, or finding an object in a scene.

````text
[markdown]
# <Feature method> (<full name>)

[markdown]
## Import resources and display image

[code]
import cv2
import matplotlib.pyplot as plt
import numpy as np

[code]
# Load the image
image1 = cv2.imread('<query image>')

# Convert the training image to RGB
training_image = cv2.cvtColor(image1, cv2.COLOR_BGR2RGB)

# Convert the training image to gray scale
training_gray = cv2.cvtColor(training_image, cv2.COLOR_RGB2GRAY)

[code]
training_image.shape

[code]
# Create test image by adding Scale Invariance and Rotational Invariance
test_image = cv2.pyrDown(training_image)
num_rows, num_cols = test_image.shape[:2]
rotation_matrix = cv2.getRotationMatrix2D((num_cols/2, num_rows/2), <angle>, 1)
test_image = cv2.warpAffine(test_image, rotation_matrix, (num_cols, num_rows))
test_gray = cv2.cvtColor(test_image, cv2.COLOR_RGB2GRAY)

[code]
# Display training image and testing image
fx, plots = plt.subplots(1, 2, figsize=(20,10))

plots[0].set_title("Training Image")
plots[0].imshow(training_image)

plots[1].set_title("Testing Image")
plots[1].imshow(test_image)
plt.show()

[markdown]
## Detect keypoints and Create Descriptor

[markdown]
<2–4 sentences: what a keypoint and a descriptor are, and what the method is invariant to.>

[code]
sift = cv2.SIFT_create()
train_keypoints, train_descriptor = sift.detectAndCompute(training_gray, None)
test_keypoints, test_descriptor = sift.detectAndCompute(test_gray, None)
print(f"Training keypoints: {len(train_keypoints)}, descriptor shape: {train_descriptor.shape}")
print(f"Test keypoints: {len(test_keypoints)}, descriptor shape: {test_descriptor.shape}")

[code]
keypoints_with_size = cv2.drawKeypoints(training_image, train_keypoints, None, flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
plt.imshow(keypoints_with_size)
plt.show()

[markdown]
## Matching Keypoints

[markdown]
### Manual matcher

[code]
def manual_match(query_descriptor, train_descriptor):
    ...   # copy from section 6.5
#------------------------------------------------------------------------------------------------------------------------------------#
manual_matches = sorted(manual_match(train_descriptor, test_descriptor), key=lambda x: x.distance)

[markdown]
### Library

[code]
# Create a Brute Force Matcher object.
bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
knn = bf.knnMatch(train_descriptor, test_descriptor, k=2)
good_matches = [best for best, second in knn if best.distance < 0.75 * second.distance]
print(f"Matches after the ratio test: {len(good_matches)}")

[code]
result = cv2.drawMatches(training_image, train_keypoints, test_gray, test_keypoints, good_matches, None, flags=2)

plt.figure(figsize=(14, 7))
plt.title('Best Matching Points')
plt.imshow(result)
plt.show()

[markdown]
<1–2 sentences: are the lines joining the same points? How many matches survived?>
````

### Template E: neural network task (Lab 7 style)

For building, training, and evaluating a CNN or another Keras model.

````text
[markdown]
# <Model or task name>

[code]
import os
os.environ["KERAS_BACKEND"] = "jax"

[code]
import keras
from keras import layers
import numpy as np
import matplotlib.pyplot as plt

[markdown]
## Keras Model Architecture Explanation

This section explains the layers used in the model below, how to configure them, and how to calculate their trainable parameters.

[markdown]
### 1. `<Layer>` Layer (<Plain name>)

**Purpose**: <what the layer does, in one or two sentences>

**Configuration**:
- `<argument>`: <what it controls> (e.g., `<argument>=<value>`)

**Parameter Calculation**:
`num_params = <formula>`

Where:
- `<symbol>`: <meaning>

[markdown]
### 2. `<Next layer>` Layer (<Plain name>)
...

[markdown]
## Small example

[code]
def conv2d(image, kernels, bias):
    ...   # copy the manual layers from section 6.6

[code]
smallImage = np.array([[...], [...]], dtype=float)
smallKernel = np.array([[...], [...]], dtype=float)
featureMap = conv2d(smallImage[:, :, np.newaxis], smallKernel[:, :, np.newaxis, np.newaxis], np.array([0.0]))
featureMap[:, :, 0]

[markdown]
<1–2 sentences: check one output value by hand.>

[markdown]
## Model Definition

[code]
inputs = keras.Input(shape=(<height>, <width>, <channels>))
x = layers.Conv2D(filters=<n>, kernel_size=3, activation="relu")(inputs)
x = layers.MaxPooling2D(pool_size=2)(x)
...
x = layers.GlobalAveragePooling2D()(x)
outputs = layers.Dense(<classes>, activation="softmax")(x)
model = keras.Model(inputs=inputs, outputs=outputs)

[code]
model.summary(line_length=80)

[markdown]
<A small table or 2–3 sentences checking the output shapes and parameter counts by hand.>

[markdown]
## Data

[code]
from keras.datasets import mnist

(train_images, train_labels), (test_images, test_labels) = mnist.load_data()
train_images = train_images.reshape((-1, 28, 28, 1))
train_images = train_images.astype("float32") / 255
test_images = test_images.reshape((-1, 28, 28, 1))
test_images = test_images.astype("float32") / 255
print(f"Train: {train_images.shape}, {train_images.dtype}, {train_images.min()} to {train_images.max()}")

[code]
... # the 3 × 3 sample grid from section 6.6

[markdown]
## Training

[code]
# Model Learning Configuration and Training
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)
history = model.fit(train_images, train_labels, epochs=5, batch_size=64, validation_split=0.1)

[markdown]
## Evaluation

[code]
test_loss, test_acc = model.evaluate(test_images, test_labels)
print(f"Test accuracy: {test_acc:.3f}")

[markdown]
<1–2 sentences: what the accuracy means, and how it compares with the training accuracy.>
````

Lab 7 itself has no small example, no shape check, and no section headings after "Model Definition". They are added here so the notebook also follows rules 2, 5, and 8.

## 8. Mistakes in the labs: copy the style, not these

Cell numbers count every cell, markdown included, starting at 1.

| Location | What to do instead |
| --- | --- |
| Lab 1, cells 3-8 | The value/reference explanation is simplified. Assignment binds a name to an object; rebinding an integer is not the same as mutating a shared list. |
| Lab 1, cells 59-61 | `listArray = [...]` is a Python list. Use `np.array(...)` for a NumPy array. |
| Lab 1, cells 63-64 | The heading says Int but the code uses `np.float16`. Keep headings and dtypes consistent. |
| Lab 2, cell 11 | `image.dtype` is a property, not `image.dtype()`. |
| Lab 2, cells 18, 20, 62 | `uint8 + 50` wraps. Convert to a wider type, add, clip, convert back (section 6.1). |
| Lab 2, cell 31 | `widht` → `width`. The comment says square but the shape is a rectangle. |
| Lab 2, cell 58 | `cv2.imshow("img.png")` fails in Colab. Read with `cv2.imread`, then `cv2_imshow(img)`. |
| Lab 2, OpenCV section | OpenCV is BGR: channel 0 is blue. |
| Lab 3, cell 9 | Displays the old `scaledImageCanva`; display `scaledImage`, the function result. |
| Lab 3, cells 18-19 | Two functions named `bilinear_interpolation`; the second replaces the first. Use different names. |
| Lab 3, cell 11 | `croped_section` → `cropped_section`. |
| Labs 2, 3, 5 | `ski.io.imshow` is deprecated. If it fails, use `plt.imshow` in the same place. |
| Lab 4, cell 2 | The helper assumes 0-255 values; add `range=(0, 256)` to the histogram calls for comparable bins. |
| Lab 4, cell 4 | Multiply by `new_max - new_min`, not `new_max`, and handle constant images before dividing. |
| Lab 4, cells 6, 8 | Lookup tables need integer 0-255 values. Equalization is for gray, matching for RGB. |
| Lab 5, cells 5, 16 | `correlation_filterSize = 5` is hard-coded and reused for convolution. Use `kernel.size` / `kernel.shape[0]`. |
| Lab 5, cells 3-27 | The demo arrays are `uint8`. With real values, `np.dot` results, element-wise products, and values stored back into a `uint8` array wrap past 255. Use float. |
| Lab 5, cell 26 | `np.random.randint` without `np.random.seed(...)` gives a new filter every run. |
| Lab 5, cells 32-33 | Average filter: output has the padded shape and loops start at 1, giving black borders. Use `np.zeros(image.shape)` and start at 0. |
| Lab 5, cells 37-38 | Median: the `[1:-1, 1:-1]` crop shifts the result one pixel. Allocate `image.shape` and do not crop. |
| Lab 5, cells 43-45 | Repeated "Laplacian second" heading and "Laplacain" typo. |
| Lab 5, cells 51, 62 | `convolve` reflects the border and flips the kernel; borders and Sobel signs differ from the manual loop. |
| Lab 5, cells 55-56 | `image - image_laplacian` leaves 0-1. Clip before displaying. |
| Lab 5, cells 59-60, 62 | Start Sobel outputs from `np.zeros_like`, not `image.copy()`. `Soble` → `Sobel`. `(x*100).astype(np.uint8)` wraps; normalize instead. |
| Lab 6, cell 4 | Empty cell. Delete it, or use it to show where the images come from. |
| Lab 6, cell 5 | `scene_gray = cv2.cvtColor(scene_image, cv2.COLOR_BGR2GRAY)` on an image that is already RGB. Use `COLOR_RGB2GRAY`. The `/content/` paths and the missing images stop the notebook from running outside that Colab session. |
| Lab 6, cells 6-9 | Two `pyrDown` calls leave a tiny image with few keypoints. "traning" → "training". |
| Lab 6, cells 12-14, 18 | Cells ending with `cv2.drawKeypoints(...)` / `cv2.drawMatches(...)` print a whole array. Assign the result and pass `None` as the output image. |
| Lab 6, cell 15 | `cmap='gray'` does nothing on an RGB image. |
| Lab 6, cells 17-19 | `bf.match` returns one match per training descriptor, so the printed 536 is the number of training keypoints, not of good matches. Use a ratio test or `crossCheck=True`. |
| Lab 6, cells 19, 21 | `plt.rcParams['figure.figsize']` changes every later figure; use `plt.figure(figsize=...)`. Cell 21's message says "training and query" but compares the scene with the test image; 1212 is the number of scene keypoints. |
| Lab 7, cell 2 | The pip output shows a `keras-nlp` / `keras-hub` version conflict. It is harmless: neither package is used. Install only what the notebook needs. |
| Lab 7, cells 3-4 | `import os` twice, and a `%%backend` cell magic that no cell uses. Keep the backend line (it must run before `import keras`) and drop the magic. |
| Lab 7, cell 6 | The text says `input_shape` is required for the first layer, but the code uses `keras.Input(shape=...)`. Describe what the code does; `input_shape=` on a layer is the old style and Keras 3 warns about it. |
| Lab 7, cells 10-16 | One heading, "Model Definition", covers the model, the data, training, and evaluation. Add `## Data`, `## Training`, and `## Evaluation`. |
| Lab 7, cell 13 | `reshape((60000, 28, 28, 1))` hard-codes the dataset size. Use `-1`, and print the shape and value range afterwards. |
| Lab 7, cell 14 | `np.random.choice` without `np.random.seed(...)` shows different images on every run. The cell also repeats the same 10 lines for train and test; a small function would do both. |
| Lab 7, cell 15 | No saved output, so the training progress is missing. Run the cell before saving, and keep `history = model.fit(...)`. Running `fit` again continues training; re-run the model cell to start fresh. |
| Lab 7, cell 17 | Empty cell. Delete it. |

## 9. Steps for every new task

1. **Read the task.** List the images, operations, and outputs it asks for, and whether the algorithm must be written by hand.
2. **Pick the closest lab** (section 3.4) and open its layout (section 3.3) and template (section 7).
3. **Make the opening cells:** title, optional goal line, imports.
4. **Load and inspect the input.** Display it; check `shape`, `dtype`, and the value range.
5. **New operation? Start small.** Show it on a tiny array first if a reader could not check it on a full image.
6. **Do one operation at a time.** Copy the algorithm from section 6 and adapt it; slices and arithmetic for simple edits, a canvas and loops for algorithms.
7. **Show each result** and add a one- or two-sentence explanation where a step is not obvious.
8. **Turn repeated code into a function** with the separator line and a clear call (Lab 3), or `manual_<name>` with numbered step comments (Lab 4).
9. **Compare with the library** when the task asks for it (`exposure`, `ski.filters`, `convolve`, `cv2.BFMatcher`). For a network, compare your hand-calculated shapes and parameter counts with `model.summary()`.
10. **Restart the kernel, run all cells, save the notebook with its outputs.** Use the file name and folder the assignment requires; mini projects go in their own folder under `miniprojects/`.

## 10. Final checklist

- [ ] The notebook does what the assignment asks.
- [ ] Its layout matches the closest lab (section 3.3).
- [ ] Title cell, optional goal line, imports before first use with the course aliases.
- [ ] Headings in their own cells, short, spelled correctly, with a space after `#`.
- [ ] One idea per cell; every operation followed by a visible result.
- [ ] Short explanations after tricky steps; "To ..." lead-ins where they fit.
- [ ] Names follow the copied lab's style; no typos copied from the labs.
- [ ] `.copy()` wherever the original must stay unchanged.
- [ ] Shapes, rows/columns, channels, dtypes, and value ranges handled; no `uint8` wrapping.
- [ ] Manual implementation before the library version, when the task is about the algorithm.
- [ ] Histogram tasks: shared plot helper, fixed 0-256 bins, labeled manual and library results.
- [ ] Filter tasks: small numeric example, float output with the image's shape, border policy stated, result clipped or normalized before display.
- [ ] Feature tasks: BGR converted at load, keypoint counts and descriptor shape printed, good matches filtered (ratio test or cross-check), keypoint lists given to `drawMatches` in the matcher's order.
- [ ] Network tasks: backend set before `import keras`, each layer explained with its parameter formula, `model.summary()` checked by hand, data shape and range printed, samples shown, training output saved, test accuracy printed.
- [ ] A fresh top-to-bottom run succeeds, and the outputs are saved.

### Instruction to reuse for future tasks

> Follow tutorial_2.0 in tutorial.md. Use Lab_1.ipynb, Lab2_CV.ipynb, Lab_3_CV.ipynb, lab4_CV.ipynb, Lab_5.ipynb, lab_6.ipynb, and lab7.ipynb as the style references. Pick the closest lab from section 3.4, copy its cell-by-cell layout from section 3.3 and its template from section 7, and write the code in the labs' style (section 5) using the corrected algorithms in section 6. Keep one idea per cell, show every result, explain tricky steps briefly, implement the algorithm by hand before any library comparison, avoid the mistakes listed in section 8, and make sure the notebook runs from top to bottom.
