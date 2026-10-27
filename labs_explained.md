# Computer Vision Labs 1-5: Complete Study Guide

This guide explains the concepts, code, calculations, and results in all five course notebooks. Read it alongside the notebooks: [Lab 1](Lab_1.ipynb), [Lab 2](Lab2_CV.ipynb), [Lab 3](Lab_3_CV.ipynb), [Lab 4](lab4_CV.ipynb), and [Lab 5](Lab_5.ipynb).

[tutorial.md](tutorial.md) explains how to write future tasks in the labs' style. This document explains what the labs teach and why their code works. Examples below follow the notebooks, with corrections explicitly identified. Cell references count both markdown and code cells, starting at 1.

## Contents

- [Before starting: notebooks, arrays, and images](#before-starting-notebooks-arrays-and-images)
- [Lab 1: Python and NumPy](#lab-1-python-and-numpy)
- [Lab 2: Images as NumPy arrays](#lab-2-images-as-numpy-arrays)
- [Lab 3: Resizing and interpolation](#lab-3-resizing-and-interpolation)
- [Lab 4: Histograms and intensity transformations](#lab-4-histograms-and-intensity-transformations)
- [Lab 5: Spatial filtering, correlation, and edges](#lab-5-spatial-filtering-correlation-and-edges)
- [Connections and revision questions](#connections-and-revision-questions)
- [Notebook coverage map](#notebook-coverage-map)
- [Cell structure to copy for new tasks](#cell-structure-to-copy-for-new-tasks) (moved to tutorial.md)

## Before starting: notebooks, arrays, and images

A notebook has two main cell types. Markdown cells explain ideas; code cells execute Python. Variables and imports stay in the running kernel, so later cells can use earlier definitions. A saved output can remain visible after its source has changed: always restart the kernel and run cells in order when checking correctness.

In a code cell, `print(value)` explicitly prints a value. A final expression such as `image.shape` is displayed automatically by the notebook. `#` begins a Python comment, while a heading such as `# NumPy` belongs in a markdown cell.

The labs use these libraries:

| Library | Role |
| --- | --- |
| NumPy, imported as `np` | Arrays, indexing, arithmetic, random numbers, histograms |
| scikit-image, imported as `ski` or via direct imports | Example images, reading/displaying images, reference processing functions |
| OpenCV, imported as `cv2` | Another image-processing library, used for reading and displaying in Lab 2 |
| Matplotlib, imported as `plt` | Image and histogram plots in Lab 4; side-by-side comparisons in Lab 5 |
| SciPy, via `from scipy.ndimage import convolve` | Library filtering, compared with the manual loops in Lab 5 |

An image is represented by a grid of pixel values:

| Image type | Example shape | Meaning |
| --- | --- | --- |
| Gray | `(512, 512)` | 512 rows and 512 columns; one intensity per pixel |
| RGB | `(512, 512, 3)` | 512 rows, 512 columns, three color components per pixel |

For an RGB image, `image[row, column]` is a three-value vector such as `[255, 0, 0]`, representing red. `image[row, column, channel]` is a single component. The first coordinate is vertical position, the second is horizontal position.

The common 8-bit type, `uint8`, stores integers from 0 through 255. For gray images, 0 is black and 255 is white. The float images used in some examples instead use 0.0 through 1.0. Shape describes layout; dtype describes storage; the actual values describe brightness and color. These are separate properties.

## Lab 1: Python and NumPy

### 1.1 Variables, assignment, and shared objects

The notebook introduces “value types” and “reference types” to explain why numbers and lists behave differently. A more accurate Python explanation is that **assignment binds a name to an object**.

```python
x = 10
y = x
y = 20
print(f"X: {x}, Y: {y}")
```

Initially, `x` and `y` refer to the integer object representing 10. `y = 20` rebinds `y`; it does not change the object referenced by `x`. The output is `X: 10, Y: 20`.

Compare that with:

```python
List_1 = [1, 2, 3]
List_2 = List_1
List_2.append(5)
print(List_1)
print(List_2)
```

Both names refer to the same list. `.append(5)` modifies that list, so both prints show `[1, 2, 3, 5]`. No independent list was created.

This explains the later use of `image.copy()`: a second name for an array is not a second array.

### 1.2 Mutable, immutable, and `id`

A mutable object can change after creation; an immutable object cannot.

| Type | Mutable? | Meaning |
| --- | --- | --- |
| `int`, `float`, `bool`, `str` | No | An apparent update normally rebinds the variable |
| `list`, `dict`, `set` | Yes | The object's contents can be modified |
| `tuple` | No | Its sequence of object references cannot be changed |
| NumPy array | Yes | Its stored elements can be changed |

`id(x)` identifies the object referenced by `x` during its lifetime. Its numeric value is not something to memorize or expect to reproduce.

With `x = 1; y = x; x = 2`, `x` now refers to a different object, while `y` still refers to 1. With a shared list, `x[0] = 100` changes the existing object, so both names still share its identity and see the new value.

**Correction:** rebinding to an integer does not necessarily allocate a brand-new object; Python may reuse existing immutable objects. The key difference is rebinding a name versus mutating an object. Also, a tuple can contain a mutable object, such as a list, whose internal contents can still change.

### 1.3 Python data types

The notebook demonstrates these common types:

| Type | Example | Purpose |
| --- | --- | --- |
| Integer | `5` | Whole numbers |
| Float | `5.3` | Approximate real-number calculations |
| Boolean | `True`, `False` | Conditions and logical values |
| String | `"Hello"` | Text |
| List | `[1, "hello"]` | Ordered collection; may mix types |
| Set | `{1, 2, 3}` | Collection of unique elements |
| Tuple | `(1, 2, 3)` | Ordered immutable sequence |
| Dictionary | `{'a': 1}` | Key-value lookup |
| None | `None` | Absence of a value |

Python has more types than this introductory list, and all these values are objects. A tuple is not restricted to pairs.

The constructor forms shown in the lab have specific default values:

```python
print(int())    # 0
print(float())  # 0.0
print(str())    # empty string
```

Therefore, `x = 5` and `x = int()` do not assign the same value. In the notebook, the constructor lines illustrate another way to create an object of that type, not an equivalent value assignment.

`type(x)` reports its type. For a NumPy array, use `.dtype` to inspect the element type instead.

### 1.4 Conditions

An `if` statement executes a block when its condition is true. `elif` tests another condition if the earlier one failed; `else` handles the remaining case.

```python
if False:
    print("Hello world 1")
elif True:
    print("Hello world 2")
else:
    print("Hello world 3")
```

Only `Hello world 2` is printed. Within one `if`/`elif`/`else` chain, the first matching branch runs. Separate `if` statements are independent. Indentation defines which lines belong to each block.

### 1.5 Loops

```python
for i in range(5):
    print(i, end="-")
```

`range(5)` supplies 0, 1, 2, 3, and 4. The upper bound is excluded. `end="-"` replaces the normal newline after each print, so the actual output is `0-1-2-3-4-`, including the final dash.

This becomes important in image processing: `range(image.shape[0])` visits every valid row index.

### 1.6 Functions

```python
def greet():
    print("Hello, world!")

greet()
```

`def` defines the function; `greet()` calls it. The body does not run merely because the definition was executed. This function prints a message and implicitly returns `None`.

In later labs, functions receive parameters such as an image and scale factors, then `return` a computed array. Printing and returning are different: returning allows another expression to use the result.

### 1.7 NumPy installation and import

The notebook includes a shell command in a code cell:

```text
!pip install numpy
```

The leading `!` is notebook/IPython syntax for running a shell command, not ordinary Python syntax. Installation makes a package available to the environment. Importing makes it available in the current Python session:

```python
import numpy as np
```

`np` is an alias, so `np.zeros(...)` calls NumPy's `zeros` function.

### 1.8 Creating arrays

**Regularly spaced values:**

```python
arangeArray = np.arange(5, 10, 1.001, dtype=np.float32)
```

The arguments mean start at 5, stop before 10, and step by approximately 1.001. The result is approximately `[5, 6.001, 7.002, 8.003, 9.004]`. Floating-point representation can introduce small rounding differences.

**Zero arrays:**

```python
oneD = np.zeros(3)
twoD = np.zeros((3, 4), dtype=np.float16)
threeD = np.zeros((3, 4, 3))
```

The shapes are `(3,)`, `(3, 4)`, and `(3, 4, 3)`. A shape tuple gives the size of each axis; the 3D example has 36 elements. Without a dtype argument, these zero arrays use floating-point storage. A zero array later serves as a blank image canvas.

**Random floating-point values:**

```python
randomArray = np.random.rand(3, 4)
```

This creates 12 random values in `[0, 1)`: zero is included, one is excluded. Re-execution normally produces different values.

**Random integers:**

```python
randomArrayInt = np.random.randint(0, 256, (3, 4))
```

The result has shape `(3, 4)` with values from 0 through 255. Here too, the upper bound is excluded. Those values fit in 8 bits, but the function call does not explicitly request `uint8` storage.

**From a list:**

```python
listArray = [1, 2, 3, 4, 5]
int_array = np.array(listArray, dtype=np.int32)
```

`listArray` is a Python list; `int_array` is a NumPy array. The lab's first “numpy array from list” print label is misleading until `np.array(...)` is actually used.

### 1.9 Array dtypes

| Dtype | Interpretation | Example use in the labs |
| --- | --- | --- |
| `np.int32` | Signed 32-bit integers | Integer array construction |
| `np.uint8` | Unsigned 8-bit integers, 0-255 | Image output canvases |
| `np.uint16` | Unsigned 16-bit integers, 0-65535 | Stores the lab's value 300 |
| `np.float16` | 16-bit floating point | Small float arrays |
| `np.float32` | 32-bit floating point | `arange` example |
| `np.float64` | 64-bit floating point | Float example |
| `np.complex64` | Complex numbers with two 32-bit float components | Values such as `3 + 4j` |

Signed integers allow negative values; unsigned integers do not. Floating-point types allow fractional values but have finite precision. In Python, `j` denotes the imaginary unit.

The notebook's “Int” example actually specifies `np.float16`, so its values are floats. Trust the dtype argument and `.dtype` output, not the heading or variable name.

An f-string such as `f"Type: {int_array.dtype}"` inserts an expression into text. `\n` adds a newline. These are display conveniences, not array operations.

### 1.10 Indexing and slicing

The lab uses:

```python
nuArray = np.array([
    [100, 120, 150],
    [200, 210, 250],
    [300, 320, 350]
])
```

Its shape is `(3, 3)`. Indices begin at zero:

| Expression | Result | Explanation |
| --- | --- | --- |
| `nuArray[1]` | `[200, 210, 250]` | Second row |
| `nuArray[2, 1]` | `320` | Third row, second column |
| `nuArray[1, 1:3]` | `[210, 250]` | Second row, columns 1 and 2 |
| `nuArray[1, :]` | `[200, 210, 250]` | Second row, all columns |
| `nuArray[:, 0]` | `[100, 200, 300]` | All rows, first column |

`start:stop` includes the start and excludes the stop. A bare `:` selects the entire axis. This same notation selects image regions and channels in Lab 2.

### 1.11 Arithmetic and Boolean masks

```python
newArr = nuArray + 20
newArr = nuArray * 20
```

A scalar operation is applied element by element. For example, the first row becomes `[120, 140, 170]` after addition, or `[2000, 2400, 3000]` after multiplication. These expressions create results; assigning them to `newArr` does not change `nuArray`. The second assignment replaces the first value of `newArr`.

```python
h = nuArray > 150
nuArray[h] = 0
```

The comparison produces a Boolean array:

```text
[[False, False, False],
 [ True,  True,  True],
 [ True,  True,  True]]
```

Assignment through this mask changes only positions marked `True`. The resulting array is:

```text
[[100, 120, 150],
 [  0,   0,   0],
 [  0,   0,   0]]
```

The value 150 remains because the condition is strictly greater than 150. This is the foundation for threshold-based pixel manipulation.

## Lab 2: Images as NumPy arrays

### 2.1 Reading color and gray images

The notebook uses:

```python
import numpy as np
import skimage as ski
```

`ski.io.imread(...)` reads image data from the supplied path or URL. The raw-string prefix `r"..."` prevents backslash escapes, which is particularly useful for Windows paths; it does not change how an ordinary HTTPS URL is downloaded.

The notebook's second read adds `as_gray=True` to request a gray image. For the RGB input in this example, conversion reduces the color components to a weighted intensity and produces a 2D floating-point image. Do not assume every image reader always returns the same dtype or value range.

For a built-in RGB example used elsewhere in the labs:

```python
image = ski.data.astronaut()
ski.io.imshow(image)
```

`imread` loads the array; `imshow` displays an array already in memory. The saved notebooks contain warnings about `ski.io.imshow` being deprecated. Lab 4 provides a Matplotlib display pattern if the environment does not support that function.

### 2.2 Image properties and conversion

| Expression | What it tells you or does |
| --- | --- |
| `type(image)` | The container type, normally `numpy.ndarray` |
| `image.shape` | Array dimensions |
| `image.dtype` | Element storage type; no parentheses |
| `image.flat` | Iterator over elements in flattened order |
| `image.flatten()` | A 1D copy of the elements |
| `image.ravel()` | A 1D array, sharing storage when possible |
| `image.reshape(...)` | Changes array layout without changing element count; does not resize the image by interpolation |
| `image.astype(np.uint8)` | Converts the values to the requested storage type |

**Correction:** the lab's prose lists `.dtype()`, but `.dtype` is a property. Also, casting does not automatically normalize values: converting 0.5 directly to an integer gives 0, not 128. A float image known to be in 0-1 can be scaled by 255 before conversion.

### 2.3 Brightness and overflow

The original brightness example is:

```python
BrightnessIncrease = image + 50
```

Its intention is to increase every component by 50. However, `uint8` cannot represent values above 255. In this operation, values wrap: 240 + 50 becomes 34 rather than a brighter value.

For saturated brightness increase on an 8-bit image, use:

```python
BrightnessIncrease = image.astype(np.int32) + 50
BrightnessIncrease = np.clip(BrightnessIncrease, 0, 255).astype(np.uint8)
ski.io.imshow(BrightnessIncrease)
```

The wider dtype holds intermediate values such as 290. `np.clip` limits them to 0-255; only then is the result converted back to `uint8`. Casting after the addition would be too late if overflow had already occurred.

### 2.4 Changing only one channel

The lab copies an image before increasing its red channel:

```python
BrightnessIncrease = image.copy()
BrightnessIncrease[:,:,0] += 50
```

The two colons select every row and column; channel 0 selects red for RGB data. This retains all three channels but still has the overflow issue above.

A corrected version is:

```python
BrightnessIncrease = image.copy()
red_values = image[:,:,0].astype(np.int32) + 50
BrightnessIncrease[:,:,0] = np.clip(red_values, 0, 255).astype(np.uint8)
```

Assigning into `BrightnessIncrease[:,:,0]` replaces one component of the existing 3D image. Assigning `BrightnessIncrease = image[:,:,0] + 50` instead replaces the variable with a 2D intensity array. A display function may render that array in grayscale or a colormap; it no longer contains an RGB triplet at each pixel.

### 2.5 Cropping

```python
row_crop = image[100:300]
column_crop = image[:,100:300]
region = image[100:300, 100:300]
```

The first keeps 200 rows and all columns. The second keeps all rows and 200 columns. The third keeps a 200-by-200 region, assuming the input is large enough.

Cropping selects existing pixels; it does not interpolate them or change their values. Basic NumPy slices can share memory with the source, so use `region = image[100:300, 100:300].copy()` before independently editing a crop.

### 2.6 Random noise images

```python
mat = np.random.rand(512, 512)
matRGB = np.random.rand(512, 512, 3)
```

`mat` gives one random intensity per pixel; `matRGB` gives three random components. Both use float values in `[0, 1)`. They look like noise because neighboring pixels have unrelated random values. These calls create noise images; they do not add noise to an existing photograph.

### 2.7 Drawing a rectangle on a canvas

The corrected version of the lab's example is:

```python
Canvas = np.zeros((512, 512))
x = 100
y = 200
width = 100
height = 200
Canvas[y:y+height, x:x+width] = 1
ski.io.imshow(Canvas)
```

The float canvas begins as black. Rows 200-399 and columns 100-199 become white. The assignment broadcasts the scalar value 1 to every selected pixel.

Although position is named `(x, y)`, array indexing is `[y, x]`: row first, column second. The original variable `widht` is misspelled, and a 100-by-200 region is a rectangle, not a square.

### 2.8 Drawing colored bands

Lab 2 loads another RGB image into `NatrureImage` and shows its saved shape `(350, 625, 3)`. The spelling is just a variable name.

```python
image = NatrureImage.copy()
image[0:100] = (255, 0, 0)
image[:,:200] = (0, 255, 0)
```

The first operation paints the top 100 rows red; the second paints the left 200 columns green. NumPy repeats each RGB triplet across the selected region. The overlapping top-left area becomes green because the second assignment runs last.

These operations overwrite pixels. They do not blend transparent lines with the original photograph.

### 2.9 Drawing a centered plus sign

```python
imCamera = ski.data.camera()
height = imCamera.shape[0]
width = imCamera.shape[1]
midHeight = int(height / 2)
midWidth = int(width / 2)
imCamera[midHeight-50:midHeight+50] = 0
imCamera[:,midWidth-50:midWidth+50] = 0
```

The camera image is gray. For its 512-by-512 shape, both midpoint indices are 256. The horizontal black band occupies rows 206-305; the vertical black band occupies columns 206-305. Their union forms a plus sign with 100-pixel-wide strokes spanning the image.

The notebook displays the image before and after each assignment so you can see the construction. Using dimensions rather than hard-coding 256 makes the midpoint calculation adapt to other sizes, although the fixed stroke width still assumes a sufficiently large image.

### 2.10 Splitting and recombining RGB

```python
red = NatrureImage.copy()
green = NatrureImage.copy()
blue = NatrureImage.copy()

red[:,:,1:3] = 0
green[:,:,0] = 0
green[:,:,2] = 0
blue[:,:,0:2] = 0

n = red + green + blue
ski.io.imshow(n)
```

Each result still has three channels. For a pixel originally `[40, 120, 200]`, the copies contain `[40, 0, 0]`, `[0, 120, 0]`, and `[0, 0, 200]`. Adding them restores `[40, 120, 200]`.

There is no overflow here because only one image contributes a nonzero value at each channel position. This does not imply that adding arbitrary RGB images is safe.

The notebook first allocates `n = np.zeros(...)` and then reassigns `n` to the sum. That allocation is unnecessary for this particular expression because the sum itself creates the result.

### 2.11 OpenCV and Google Colab

The final section introduces:

```python
import cv2
from google.colab.patches import cv2_imshow
```

The notebook uses `!curl -o img.png URL` to download an image into a local file. The `-o` option selects the output filename; the exclamation mark runs the command from a notebook cell.

After downloading in Colab:

```python
img = cv2.imread(r"/content/img.png")
cv2_imshow(img)
```

`/content/` is a Colab path. Use the actual local path outside Colab. If reading fails, `cv2.imread` can return `None`, so check the path before trying to display or modify the result.

The original `cv2.imshow("img.png")` cell is incorrect: ordinary OpenCV `imshow` expects a window name and image data, and Colab disables that desktop-window function. The notebook's working display uses `cv2_imshow(img)`.

OpenCV normally reads color images in **BGR** order; scikit-image uses **RGB** in these examples. Thus OpenCV channel 0 is blue, not red. Colab's OpenCV display helper handles that convention. When using Matplotlib to show an OpenCV color image, convert BGR to RGB first.

The OpenCV array is still a NumPy array. Its `img + 50` example has the same `uint8` overflow concern as the earlier brightness calculation.

## Lab 3: Resizing and interpolation

### 3.1 What interpolation means

Resizing changes how many pixels represent an image. A larger image needs additional pixel values; interpolation specifies how to choose them from the existing image. It does not recover new detail that was never recorded.

Lab 3 demonstrates three operations:

| Operation | Rule | Typical effect |
| --- | --- | --- |
| Nearest-neighbor enlargement | Repeat an existing pixel value | Sharp block boundaries; pixelated appearance |
| Block-average shrinking | Average a group of input pixels | Smaller image with local smoothing |
| Bilinear resizing | Weighted combination of four neighboring pixels | Smoother transitions |

The examples use RGB `uint8` images. Their access to `image.shape[2]` means they do not directly support a 2D gray image.

### 3.2 Fixed horizontal enlargement

`ski.data.astronaut()` gives the lab a `(512, 512, 3)` image. It first doubles only the width:

```python
scaledImageCanva = np.zeros((512, 1024, 3), dtype=np.uint8)
for i in range(image.shape[0]):
    for j in range(image.shape[1]):
        scaledImageCanva[i, j*2:(j*2)+2] = image[i,j]
```

The outer loop visits rows; the inner loop visits columns. Input pixel `(i, j)` is copied to output columns `2*j` and `2*j + 1` in row `i`. Selecting no explicit channel index copies all three components.

For one row:

```text
Input:   A B C
Output:  A A B B C C
```

For `j = 3`, the destination slice is `6:8`, which contains columns 6 and 7. NumPy broadcasts the source RGB vector into both destination pixels. The output height is unchanged, so the image becomes wider without becoming taller.

### 3.3 General nearest-neighbor enlargement

The reusable form accepts positive integer width and height multipliers:

```python
def nearest_neighbor_upscale(image, width_scale, height_scale):
    height, width, channels = image.shape
    scaledImageCanva = np.zeros(
        (height*height_scale, width*width_scale, channels),
        dtype=np.uint8
    )
    for i in range(height):
        for j in range(width):
            scaledImageCanva[
                i*height_scale:(i+1)*height_scale,
                j*width_scale:(j+1)*width_scale
            ] = image[i,j]
    return scaledImageCanva
```

This is the lab's algorithm with the shape calculation split into readable lines. Each source pixel fills a rectangle with `height_scale` rows and `width_scale` columns.

```text
Input:          Both scales = 2:
A B             A A B B
C D             A A B B
                C C D D
                C C D D
```

For the astronaut image and both scales equal to 3, the output shape is `(1536, 1536, 3)`. The number of pixels increases by 9, while the channel count remains 3.

The parameter order is `(image, width_scale, height_scale)`, but the output shape is `(height, width, channels)`. Keep that distinction clear.

**Correction:** the notebook inspects `scaledImage.shape` and then displays the old `scaledImageCanva`. Display `scaledImage` to see the function's output. This block-replication function is for integer enlargement, not arbitrary fractional resizing.

### 3.4 Zooming into a region

```python
cropped_section = image[0:200, 100:300]
zoomed_image = nearest_neighbor_upscale(cropped_section, 2, 2)
ski.io.imshow(zoomed_image)
```

The crop selects the top 200 rows and columns 100-299, giving `(200, 200, 3)`. Doubling each spatial dimension produces `(400, 400, 3)`.

Zooming here means crop first, then enlarge the selected region. The crop discards the surroundings; enlargement repeats the retained pixels. The original variable spelling `croped_section` is corrected above.

### 3.5 Shrinking with block means

The notebook reduces a 512-by-512 image to 256-by-256:

```python
shrinked = np.zeros((256, 256, 3), dtype=np.uint8)
for i in range(shrinked.shape[0]):
    for j in range(shrinked.shape[1]):
        for k in range(shrinked.shape[2]):
            tempArray = image[i*2:(i*2)+2, j*2:(j*2)+2, k]
            shrinked[i,j,k] = tempArray.mean()
```

Unlike enlargement, the loops visit output positions. Each output component is the mean of a 2-by-2 input block in the same channel:

```text
Input channel block:
10  20
30  40

Output component = (10 + 20 + 30 + 40) / 4 = 25
```

The `k` loop handles red, green, and blue separately. `.mean()` produces a fractional result when needed; storing it in the `uint8` output discards the fractional part.

This is block averaging, not nearest-neighbor shrinking. Averaging smooths local variation before reducing the number of pixels, which can reduce aliasing: misleading patterns caused by sampling fine detail too sparsely. A 2-by-2 average does not eliminate every possible artifact.

The fixed output shape and block size assume the lab's input dimensions. For other sizes, define how to handle incomplete edge blocks. The standalone `512/2` cell illustrates the target size, but Python `/` returns `256.0`; array dimensions need integers.

### 3.6 Bilinear interpolation at a point

The first bilinear function receives four corner samples `(x, y, value)` and a point inside their rectangle. It sorts the samples, unpacks their coordinates, checks that they form a rectangle, and checks that the requested point lies inside it.

Let the corners be:

```text
(x1, y1): q11       (x2, y1): q21
(x1, y2): q12       (x2, y2): q22
```

Define horizontal and vertical fractions:

```text
u = (x - x1) / (x2 - x1)
v = (y - y1) / (y2 - y1)
```

The interpolated value is:

```text
q = q11*(1-u)*(1-v) + q21*u*(1-v) + q12*(1-u)*v + q22*u*v
```

The lab expresses the same calculation using coordinate distances divided by the rectangle area. The four weights sum to 1 for a nondegenerate rectangle. At a corner, that corner's weight becomes 1; at the center, every weight is 0.25.

For the lab's samples `[(1,1,1), (1,2,2), (2,1,3), (2,2,4)]`, the center `(1.5, 1.5)` gives `(1 + 2 + 3 + 4)/4 = 2.5`.

`sorted(points)` orders tuples by x, then y. Unpacking assigns the four samples to named variables; the underscored coordinate names are used to verify alignment. `raise ValueError(...)` stops execution when the supplied geometry is invalid.

The denominator must not be zero: the rectangle needs positive width and height. Adding `0.0` to the denominator, as in the notebook, is not a zero-division safeguard.

### 3.7 Bilinear interpolation for a whole image

The second function maps every output pixel back to a fractional input coordinate:

```python
def bilinear_resize(image, new_width, new_height):
    height, width, channels = image.shape
    resized_image = np.zeros(
        (new_height, new_width, channels), dtype=np.uint8
    )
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
            resized_image[i,j] = (
                a * (1-x_weight) * (1-y_weight)
                + b * x_weight * (1-y_weight)
                + c * (1-x_weight) * y_weight
                + d * x_weight * y_weight
            )
    return resized_image
```

This preserves the notebook's calculation but uses a distinct function name. The original defines two unrelated functions named `bilinear_interpolation`, causing the image version to replace the point version.

The calculation works as follows:

1. `x_scale` and `y_scale` convert output positions into input positions.
2. `int(x)` and `int(y)` give the lower neighboring indices because these coordinates are nonnegative.
3. `min(..., width-1)` and `min(..., height-1)` prevent the upper neighbor from exceeding the image boundary.
4. Fractional parts give the interpolation weights.
5. The four RGB vectors are combined component by component; a separate channel loop is unnecessary.
6. Assignment into `uint8` converts the floating-point result to an integer.

For a fractional input position `(x, y) = (10.25, 20.5)`, the weights for `a`, `b`, `c`, and `d` are 0.375, 0.125, 0.375, and 0.125. If one channel's corner values are 0, 100, 200, and 240, the result is `117.5`, stored as 117 in this output array.

The lab's `new_width = 300` and `new_height = 200` produce shape `(200, 300, 3)`. Its coordinate rule is `x = j * width / new_width`, not an endpoint-aligned or half-pixel mapping. Different libraries can use different coordinate conventions, so correct implementations need not produce identical values.

At an enlarged image's right or bottom edge, the clamping may make two neighbors the same input pixel. Their weights then combine naturally. Dimensions must be positive integers. This simple bilinear implementation does not include an additional antialiasing filter for strong reductions.

## Lab 4: Histograms and intensity transformations

### 4.1 What a histogram represents

A histogram counts how many pixels have each intensity. For an 8-bit gray image, there are 256 possible intensities:

```text
h(k) = number of pixels whose intensity equals k
```

The horizontal axis is intensity; the vertical axis is pixel count. A narrow occupied intensity range often indicates low contrast. Concentration at low values indicates many dark pixels; concentration at high values indicates many bright pixels. These observations describe the distribution, not whether the photograph is good or bad.

A histogram does not retain pixel positions. Two images can have the same histogram but completely different spatial arrangements.

RGB images have a distribution for each channel. Lab 4 processes and plots the channels independently in its matching example.

### 4.2 Imports and the shared plotting helper

Lab 4 switches to direct imports:

```python
import numpy as np
import matplotlib.pyplot as plt
from skimage import exposure, data, io
```

`data.camera()` supplies the gray example; `io.imread(...)` loads source and reference images; `exposure` supplies the comparison algorithms. The notebook also imports `color` and `urllib.request`, but does not use them.

Its `plot_img_and_hist(image, title, bins=256)` helper creates an image plot and histogram side by side. This version includes one explicit improvement: fixed histogram bin limits for comparable 8-bit plots.

```python
def plot_img_and_hist(image, title, bins=256):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    if len(image.shape) == 2:
        axes[0].imshow(image, cmap="gray", vmin=0, vmax=255)
        axes[1].hist(
            image.ravel(), bins=bins, range=(0, 256),
            color="black", alpha=0.7
        )
    else:
        axes[0].imshow(image)
        colors = ["red", "green", "blue"]
        for i, c in enumerate(colors):
            axes[1].hist(
                image[:,:,i].ravel(), bins=bins, range=(0, 256),
                color=c, alpha=0.5
            )
    axes[0].set_title(title)
    axes[0].axis("off")
    axes[1].set_title("Histogram")
    axes[1].set_xlim([0, 256])
    plt.tight_layout()
    plt.show()
```

`plt.subplots(1, 2)` creates one row with two plotting areas. `axes[0]` displays the image, and `axes[1]` displays the counts. `.ravel()` supplies a 1D sequence of pixel intensities; `enumerate(colors)` supplies both a channel index and its plotting color. `alpha` controls transparency so overlapping traces remain visible.

`vmin` and `vmax` fix the gray display scale. `axis("off")` hides image axes; `tight_layout()` adjusts spacing; `show()` displays the figure. `set_xlim` controls the visible horizontal range but, by itself, does not set histogram bin edges.

This helper assumes gray values on a 0-255 scale and ordinary RGB input. For a gray float image in 0-1, change the display and histogram ranges or explicitly convert its scale first.

### 4.3 Creating a low-contrast image

```python
img_original = data.camera()
img_low_contrast = (img_original.astype(float) / 255.0) * 50.0 + 100.0
img_low_contrast = img_low_contrast.astype(np.uint8)
```

Dividing by 255 maps the original range to 0-1. Multiplication by 50 compresses it to 0-50, and addition of 100 shifts it to 100-150.

Original black becomes 100, original white becomes 150, and a middle value becomes approximately 125. Dark and bright regions become closer in intensity, making the image look washed out. Converting to integers loses some distinctions between neighboring original values; later stretching cannot recover those exact discarded values.

### 4.4 Contrast stretching

Contrast stretching linearly maps the observed minimum and maximum into a chosen range:

```text
output = (input - old_min) / (old_max - old_min)
         * (new_max - new_min) + new_min
```

Each part has a role: subtraction moves the minimum to zero, division normalizes the original span, multiplication sets the new span, and the final addition sets the new minimum.

For input range 100-150 and output range 0-255:

| Input | Normalized value | Output before integer conversion |
| --- | --- | --- |
| 100 | 0 | 0 |
| 110 | 0.2 | 51 |
| 125 | 0.5 | 127.5 |
| 150 | 1 | 255 |

**Correction:** the notebook multiplies by `new_max` instead of `new_max - new_min`. Those agree only when `new_min` is zero, as in its demonstrated call.

Here is a corrected version for nonempty 8-bit input and `0 <= new_min <= new_max <= 255`. It also defines a policy for constant images:

```python
def manual_contrast_stretch(img, new_min, new_max):
    img_min = float(img.min())
    img_max = float(img.max())
    if img_max == img_min:
        return np.full(img.shape, new_min, dtype=np.uint8)
    stretched = (
        (img.astype(float) - img_min) / (img_max - img_min)
        * (new_max - new_min) + new_min
    )
    return np.clip(stretched, new_min, new_max).astype(np.uint8)
```

A constant image has no intensity span to stretch, so ordinary division would fail. Filling with `new_min` is the explicit policy chosen here, not a rule from the original notebook.

The lab compares with:

```python
img_stretched_skimage = exposure.rescale_intensity(
    img_low_contrast, out_range=(0, 255)
)
```

It also prints minima and maxima to check the result. Stretching changes contrast by a single linear transformation; it does not use intensity frequencies to redistribute values.

### 4.5 PDF and CDF

The next algorithms use normalized counts and cumulative counts.

```text
pdf(k) = h(k) / N
cdf(k) = pdf(0) + pdf(1) + ... + pdf(k)
```

`N` is the total number of pixels. The lab calls the normalized histogram a probability distribution function (PDF); for discrete intensities, it is a probability mass function. Its entries sum to approximately 1.

The CDF is the fraction of pixels with intensity less than or equal to `k`. It never decreases and reaches approximately 1 by the highest occupied intensity.

For four possible levels and counts `[2, 1, 1, 0]`:

| Intensity | Count | Probability | Cumulative probability |
| --- | --- | --- | --- |
| 0 | 2 | 0.50 | 0.50 |
| 1 | 1 | 0.25 | 0.75 |
| 2 | 1 | 0.25 | 1.00 |
| 3 | 0 | 0.00 | 1.00 |

`cumsum()` is the NumPy operation that creates these running totals.

### 4.6 Manual histogram equalization

The notebook uses:

```python
def manual_histogram_equalization(img):
    hist, bins = np.histogram(img.flatten(), 256, [0, 256])
    pdf = hist / len(img.flatten())
    cdf = pdf.cumsum()
    cdf_m = cdf * (len(pdf) - 1)
    map_to_s = cdf_m.astype("uint8")
    img_equalized = map_to_s[img]
    return img_equalized
```

Read it line by line:

1. `np.histogram` returns 256 counts and 257 bin edges. With 8-bit integer input and these limits, each count corresponds to one intensity.
2. `len(img.flatten())` counts pixels in this gray-image example; `img.size` would also give that count without making another flattened copy.
3. Dividing by the count gives probabilities.
4. `.cumsum()` converts them to cumulative probabilities.
5. `len(pdf) - 1` is 255, the maximum 8-bit output value.
6. Casting forms a 256-entry integer lookup table, discarding fractional parts.
7. `map_to_s[img]` replaces each original intensity with the table entry at that index.

The indexing in the last line is powerful: if `img` contains a pixel with value 100, the result at that position is `map_to_s[100]`. NumPy applies this lookup to the whole array while preserving its shape.

Using the four-level example above and a maximum output of 3 gives the table `[1, 2, 3, 3]` after truncation of `[1.5, 2.25, 3, 3]`. Input `[0, 0, 1, 2]` becomes `[1, 1, 2, 3]`.

This demonstrates two limitations: the output histogram need not be perfectly uniform, and the minimum output need not be zero. The lab uses direct CDF mapping without subtracting the first nonzero CDF value. With a constant nonempty input, this particular mapping sends the occupied intensity to 255.

Assume a nonempty 2D `uint8` image. Floating-point values cannot directly index this lookup table, and equalizing a combined RGB histogram is not the same as the gray procedure demonstrated here.

### 4.7 The library equalization comparison

```python
img_unequalized = data.camera()
img_eq_manual = manual_histogram_equalization(img_unequalized)
img_eq_skimage = exposure.equalize_hist(img_unequalized)
img_eq_skimage = (img_eq_skimage * 255).astype(np.uint8)
```

The notebook scales the library's 0-1 floating-point result into the 0-255 display range and shows the original, manual result, and library result using the same helper.

Equalization uses the image's intensity distribution to allocate output values. It is not merely adding brightness or linearly stretching endpoints, and it can also make noise or unwanted variation more visible.

### 4.8 Histogram matching: source and reference

Matching transforms a source image so its intensity distribution resembles that of a reference image. The reference specifies the target distribution; the two images do not need equal width and height.

The notebook reads two remote images with `io.imread(src_url)` and `io.imread(ref_url)`, then plots each. Its “cinematic” descriptions are illustrative labels: inspect the actual loaded images instead of assuming a URL's appearance or availability.

Matching does not copy the reference's objects, positions, or texture. It changes the source's intensities using a statistical mapping. Applied independently to RGB channels, it can change the source's color balance.

### 4.9 Calculating a channel CDF

```python
def calculate_cdf(channel):
    hist, _ = np.histogram(channel.flatten(), 256, [0, 256])
    cdf = hist.cumsum()
    cdf_normalized = cdf / float(cdf.max())
    return cdf_normalized
```

`_` indicates that the returned histogram edges are unused. Since cumulative counts are nondecreasing, the maximum is the total number of counted pixels. Dividing by it turns cumulative counts into cumulative probabilities.

This is equivalent to normalizing counts before taking the cumulative sum, apart from floating-point rounding. It assumes a nonempty channel with values in the counted range; otherwise, the normalization denominator can be zero.

### 4.10 Building and applying the matching table

```python
def manual_match_histograms(src, ref):
    matched = np.zeros_like(src)
    for c in range(src.shape[2]):
        src_channel = src[:,:,c]
        ref_channel = ref[:,:,c]
        src_cdf = calculate_cdf(src_channel)
        ref_cdf = calculate_cdf(ref_channel)

        mapping = np.zeros(256, dtype=np.uint8)
        for src_pixel_val in range(256):
            closest_match = np.argmin(
                np.abs(ref_cdf - src_cdf[src_pixel_val])
            )
            mapping[src_pixel_val] = closest_match

        matched[:,:,c] = mapping[src_channel]
    return matched
```

`np.zeros_like(src)` preserves the source shape and dtype. The outer loop processes each channel. The inner loop considers each possible intensity, not each image pixel.

Suppose source intensity 100 has cumulative probability 0.60. The function searches the reference CDF for a value nearest 0.60. If reference intensity 140 has the closest value, then `mapping[100] = 140`: every source pixel with that channel intensity becomes 140.

`ref_cdf - src_cdf[src_pixel_val]` subtracts one probability from all 256 reference probabilities. `np.abs` measures unsigned differences; `np.argmin` returns the index of the smallest difference. If several entries tie, it returns the first minimum.

Finally, `mapping[src_channel]` applies the chosen values to every pixel in that channel. Repeating for all RGB channels completes the output.

This manual method assumes nonempty RGB `uint8` images. A gray image has no third axis, and a float image needs an appropriate representation before it can index an integer lookup table.

### 4.11 The library matching comparison

```python
img_matched_skimage = exposure.match_histograms(
    src_img, ref_img, channel_axis=-1
)
```

`channel_axis=-1` means the final array axis contains the channels. Compare the manual result with this library result using both image appearance and per-channel histograms.

Exact pixel equality is not the requirement: the manual method chooses a nearest CDF entry in a fixed 256-level table, while another implementation can interpolate the distribution mapping differently. Independent channel matching also does not ensure that relationships between RGB channels match those of the reference.

### 4.12 Comparing the three transformations

| Method | Information it uses | Main calculation | Goal |
| --- | --- | --- | --- |
| Stretching | Input minimum and maximum | Linear range mapping | Expand a narrow intensity span |
| Equalization | Input histogram/CDF | Map through the source CDF | Redistribute intensities using their frequency |
| Matching | Source and reference CDFs | Map source cumulative probabilities toward reference probabilities | Resemble a target distribution |

All three normally preserve image dimensions. They change values, whereas the geometric operations in Lab 3 change dimensions or the selected region.

## Lab 5: Spatial filtering, correlation, and edges

Lab 4 changed each pixel using only that pixel's own value. Lab 5 changes each pixel using its **neighborhood**: a small window of surrounding values. This is called spatial filtering. The notebook first builds the idea on tiny 1D and 2D arrays where every output can be checked by hand, then applies the same loop to real images for blurring, noise removal, sharpening, and edge detection.

### 5.1 What a filter (kernel) does

A filter, also called a kernel or mask, is a small array of weights. To filter an image:

1. Place the filter over a window of the input.
2. Multiply each input value by the weight on top of it.
3. Add the products. The sum is one output value.
4. Slide the window one position and repeat.

```text
input window   [ 0  0  1  0  0 ]
filter         [ 1  2  5  7  8 ]
products       [ 0  0  5  0  0 ]   ->  sum = 5
```

The weights decide what the filter does. Equal positive weights average (blur). Weights that subtract neighbors from each other respond to change (edges). The median filter is the exception in this lab: it sorts the window instead of computing a weighted sum, so it has no weights.

Lab 5's imports add one new library:

```python
import numpy as np
import skimage as ski
import matplotlib.pyplot as plt
from scipy.ndimage import convolve
```

`scipy.ndimage.convolve` is the library version of the filtering loops that the notebook writes by hand. SciPy must be installed alongside NumPy and scikit-image.

### 5.2 1D correlation without padding

The notebook starts with an **impulse**: an array of zeros with a single 1.

```python
zeroArray_5 = np.zeros(5, dtype=np.uint8)
zeroArray_5[2] = 1                      # [0, 0, 1, 0, 0]

correlation_filterSize = 5
correlation_filter = np.array([1,2,5,7,8], dtype=np.uint8)
```

If the filter must lie completely inside the input, the number of positions it can take is:

```text
output size = input size - filter size + 1
```

For a 5-element input and 5-element filter there is exactly `5 - 5 + 1 = 1` position. This is called a **valid** output: no position uses values from outside the input.

```python
correlation_newMatrixSize = zeroArray_5.size - correlation_filter.size + 1
correlation_newMatrix = np.zeros(correlation_newMatrixSize, dtype=np.uint8)

for i in range(correlation_newMatrixSize):
    correlation_newMatrix[i] = np.dot(zeroArray_5[i:i+correlation_filterSize], correlation_filter)
```

`zeroArray_5[i:i+5]` is the window starting at position `i`. `np.dot` multiplies matching elements and adds them, which is exactly steps 2 and 3 above. The only nonzero product is `1 × 5`, so the result is `[5]`: the filter's center weight.

### 5.3 A larger input: correlation reverses an impulse

With a 7-element impulse, `7 - 5 + 1 = 3` windows fit:

```python
zeroArray_7 = np.zeros(7, dtype=np.uint8)
zeroArray_7[3] = 1                      # [0, 0, 0, 1, 0, 0, 0]
```

| `i` | Window `zeroArray_7[i:i+5]` | Weight under the 1 | Output |
| --- | --- | --- | --- |
| 0 | `[0, 0, 0, 1, 0]` | `correlation_filter[3] = 7` | 7 |
| 1 | `[0, 0, 1, 0, 0]` | `correlation_filter[2] = 5` | 5 |
| 2 | `[0, 1, 0, 0, 0]` | `correlation_filter[1] = 2` | 2 |

The output `[7, 5, 2]` is the middle of the filter **in reverse order**. As the window slides right, the single 1 moves left inside it and meets earlier and earlier weights. This is the defining property of correlation: an impulse produces a flipped copy of the filter.

### 5.4 Convolution: flip the filter, then correlate

Convolution is correlation with the filter reversed first:

```python
convolution_filter = correlation_filter[::-1]     # [8, 7, 5, 2, 1]

for i in range(convolution_newMatrixSize_7):
    convolution_newMatrix_7[i] = np.dot(zeroArray_7[i:i+correlation_filterSize], convolution_filter)
```

`[::-1]` is a slice with step −1; it reads the array backward. The result is `[2, 5, 7]`: the middle of the original filter in its **original** order. Flipping twice cancels out, so convolving with an impulse reproduces the filter itself.

In formula form, for a filter `w` whose positions are counted from its center (`s = -a ... a`):

```text
correlation:  g(x) = Σ w(s) · f(x + s)
convolution:  g(x) = Σ w(s) · f(x - s)
```

Two consequences matter later in the lab:

- For a **symmetric** filter, such as the average filter and the Laplacian kernel, correlation and convolution give identical results.
- For a **non-symmetric** filter, such as Sobel, they differ. Library `convolve` functions flip the kernel; the notebook's manual loops do not.

The notebook reuses `correlation_filterSize` as the window length here. That works only because both filters have five elements; `convolution_filter.size` states the intent directly.

### 5.5 Padding in 1D: keeping the output size

A valid output is shorter than the input. To keep the same size, add extra values around the input before filtering. For an odd filter size `K`, padding `K // 2` values on each side gives an output the same size as the input:

```python
correlation_newMatrix_paddingSize = int(correlation_filterSize/2)       # 2
correlation_newMatrix_padding = np.pad(zeroArray_5, correlation_newMatrix_paddingSize, mode='constant')
# [0, 0, 0, 0, 1, 0, 0, 0, 0]
```

`np.pad(array, 2, mode='constant')` adds two zeros to each end, giving 9 elements. The general size rule becomes:

```text
output size = input size + 2 × padding - filter size + 1
            = 5 + 4 - 5 + 1 = 5
```

The loop now runs over all five original positions:

```python
NewMatrix_5 = np.zeros(zeroArray_5.size, dtype=np.uint8)
for i in range(zeroArray_5.size):
  NewMatrix_5[i] = np.dot(correlation_newMatrix_padding[i:i+correlation_filterSize], correlation_filter)
# [8, 7, 5, 2, 1]
```

The output is the whole filter reversed, as section 5.3 predicts. Window `i` of the padded array is centered on original element `i`, so output position `i` belongs to input position `i`. This alignment is what the image filters below rely on.

`int(5/2)` and `5 // 2` both give 2. Zero padding is the simplest choice, but it acts like a black frame around the input. Other modes copy real values outward instead: `mode='edge'` repeats the border value and `mode='reflect'` mirrors the input.

### 5.6 2D correlation with padding

The same idea in two dimensions uses a 3×3 impulse, a 5×5 filter, and two rows and columns of zero padding:

```python
correlation_2dMatrixSize_3 = (3,3)
correlation_2dMatrix_3 = np.zeros(correlation_2dMatrixSize_3, dtype=np.uint8)
correlation_2dMatrix_3[1,1] = 1
correlation_2dPadding_3 = np.pad(correlation_2dMatrix_3, 2, mode='constant')   # 7×7
correlation_2dFilter_5 = np.random.randint(0, 10, (5,5), dtype=np.uint8)

correlation_2dNewMatrix_3 = np.zeros(correlation_2dMatrixSize_3, dtype=np.uint8)
for i in range(correlation_2dMatrixSize_3[0]):
    for j in range(correlation_2dMatrixSize_3[1]):
        correlation_2dNewMatrix_3[i,j] = np.sum(correlation_2dPadding_3[i:i+correlation_filterSize, j:j+correlation_filterSize] * correlation_2dFilter_5)
```

In 2D, `np.dot` is replaced by element-wise `*` followed by `np.sum`. `i` selects rows and `j` selects columns, as in Labs 2 and 3.

With the saved random filter

```text
[[7, 3, 7, 2, 1],
 [4, 5, 4, 8, 3],
 [8, 6, 1, 9, 6],
 [0, 3, 4, 5, 9],
 [1, 9, 0, 2, 8]]
```

the output is

```text
[[5, 4, 3],
 [9, 1, 6],
 [8, 4, 5]]
```

This is the filter's center 3×3 block (`[[5,4,8],[6,1,9],[3,4,5]]`) rotated by 180°. In 2D, "reversing" means flipping both up–down and left–right, so `w[::-1, ::-1]` is the 2D version of `w[::-1]`.

Two cautions for this cell:

- `np.random.randint` gives a different filter on every run because no random seed is set. A rerun will not reproduce the saved numbers; call `np.random.seed(0)` first, or write the filter out as a literal, if the output must be repeatable.
- Every array here is `uint8`. With an impulse input, the sums never exceed 9. With a real input, values wrap past 255 (as in Lab 2's brightness example). This happens in the `uint8` element-wise products and in `np.dot`, and again when a result is stored into the `uint8` output array. (`np.sum` itself widens `uint8` to a larger integer type.) Use float arrays for filter inputs and outputs.

### 5.7 Average (box) filter on an image

The notebook loads a gray image with `as_gray=True`, which gives `float64` values from 0.0 to 1.0. A 5×5 average filter has 25 equal weights that sum to 1:

```python
averageFilter = np.ones((5,5))/25       # every weight is 0.04
```

Each output pixel becomes the mean of the 25 pixels around it. Fine detail and noise, which change from pixel to pixel, are averaged away, so the image is blurred. Because the weights sum to 1, a region of constant brightness keeps the same value: the overall brightness is preserved.

The notebook pads by 2 (`5 // 2`) and loops:

```python
imageCopyPadding = image.copy()
imageCopyPadding = np.pad(image, 2, mode='constant')

newImage = np.zeros(imageCopyPadding.shape)
for i in range(1, image.shape[0]):
    for j in range(1, image.shape[1]):
        newImage[i][j] = np.sum(imageCopyPadding[i:i+5, j:j+5]*averageFilter)
```

The window `imageCopyPadding[i:i+5, j:j+5]` is centered on original pixel `(i, j)`, exactly as in section 5.5. The display cell uses `plt.subplots(1, 2, figsize=(12, 6))` to show the original and filtered images side by side, like Lab 4's helper.

**Corrections:**

- `range(1, ...)` skips row 0 and column 0, which remain black. Start both loops at 0.
- `newImage` has the padded shape, four rows and columns larger than the image. The extra bottom and right strip is never filled and appears as a black border. Allocate the output with the original image's shape.
- The first `image.copy()` is immediately replaced; `np.pad` already returns a new array.
- `newImage[i][j]` works, but `newImage[i, j]` is the usual NumPy form used elsewhere in the labs.

Corrected version:

```python
imagePadding = np.pad(image, 2, mode='constant')
newImage = np.zeros(image.shape)
for i in range(image.shape[0]):
    for j in range(image.shape[1]):
        newImage[i, j] = np.sum(imagePadding[i:i+5, j:j+5] * averageFilter)
```

Zero padding still darkens a thin band around the edge, because some of the 25 values averaged there are padded zeros. `mode='edge'` or `mode='reflect'` avoids this.

### 5.8 Median filter for salt-and-pepper noise

Salt-and-pepper noise scatters isolated pixels that are fully white (salt) or fully black (pepper). An average filter spreads each of these extreme values into its neighbors, leaving gray smudges. The **median** filter instead sorts the window's values and takes the middle one. One extreme pixel in a 3×3 window becomes the first or last value after sorting, so it is never chosen while most of the window is ordinary image.

```text
window values:  12 14 13 15 255 14 13 12 14
sorted:         12 12 13 13 14 14 14 15 255
median (5th):   14            mean would be ≈ 40
```

The notebook pads by 1 for a 3×3 window and applies `np.median` to each window:

```python
saltPepperImageCopyPadding = np.pad(saltPepperImage, 1, mode='constant')

newSaltPepperImage = np.zeros(saltPepperImageCopyPadding.shape)
for i in range(saltPepperImage.shape[0]):
    for j in range(saltPepperImage.shape[1]):
        newSaltPepperImage[i][j] = np.median(saltPepperImageCopyPadding[i:i+3, j:j+3])
newSaltPepperImage = newSaltPepperImage[1:-1, 1:-1]
```

**Correction:** the final crop shifts the result by one pixel. The window at `[i:i+3, j:j+3]` is centered on original pixel `(i, j)`, so the correct results are already at rows `0 … H-1` and columns `0 … W-1`. Cropping `[1:-1, 1:-1]` drops the first row and column and keeps one unfilled row and column of zeros at the bottom and right. As in section 5.7, allocate the output with the image's shape and do not crop:

```python
saltPepperPadding = np.pad(saltPepperImage, 1, mode='constant')
newSaltPepperImage = np.zeros(saltPepperImage.shape)
for i in range(saltPepperImage.shape[0]):
    for j in range(saltPepperImage.shape[1]):
        newSaltPepperImage[i, j] = np.median(saltPepperPadding[i:i+3, j:j+3])
```

The median is a **non-linear** filter. It cannot be written as a weighted sum, so it cannot be performed with `convolve`. It removes isolated noise while keeping edges sharper than averaging, because the output is always one of the window's real values.

### 5.9 The library median

```python
n = ski.filters.median(saltPepperImage)
```

With no `footprint` argument, scikit-image uses a 3×3 square window for a 2D image, the same window as the manual loop. Away from the borders, the corrected manual result and the library result agree. They can differ at the border because the library repeats edge pixels instead of padding with zeros. `n` is a short name for a result that is displayed once; a descriptive name such as `medianSkimage` is clearer in new work.

### 5.10 The Laplacian: a second derivative by hand

Edges are places where intensity changes quickly. A first derivative measures the change; a **second derivative** measures how the change itself changes. For an image, the Laplacian adds the second derivative across rows and the second derivative across columns. For pixel `(i, j)` this becomes the four-neighbor formula:

```text
∇²f(i, j) = f(i+1, j) + f(i-1, j) + f(i, j+1) + f(i, j-1) - 4·f(i, j)
```

It compares a pixel with the average of its four neighbors. In a flat region the neighbors equal the center, so the result is 0.

The notebook uses a 6×6 test image with a horizontal step edge, three rows of 50 above three rows of 100:

```python
matrix3 = np.array([[50, 50, 50, 50, 50, 50],
                   [50, 50, 50, 50, 50, 50],
                   [50, 50, 50, 50, 50, 50],
                   [100, 100, 100, 100, 100, 100],
                   [100, 100, 100, 100, 100, 100],
                   [100, 100, 100, 100, 100, 100]])
```

The loop applies the formula to every pixel except the border, which has no complete set of four neighbors, and prints each calculation:

```python
laplacian_image2d_second = np.zeros_like(matrix3)
for i in range(1,matrix3.shape[0]-1):
    for j in range(1,matrix3.shape[1]-1):
        laplacian_image2d_second[i, j] = matrix3[i+1,j] + matrix3[i-1,j] + matrix3[i,j+1] + matrix3[i,j-1] - 4*matrix3[i,j]
```

| Row | Below + above + right + left | − 4 × center | Result |
| --- | --- | --- | --- |
| 1 (inside the 50 region) | 50 + 50 + 50 + 50 | − 200 | 0 |
| 2 (last 50 row) | 100 + 50 + 50 + 50 | − 200 | **+50** |
| 3 (first 100 row) | 100 + 50 + 100 + 100 | − 400 | **−50** |
| 4 (inside the 100 region) | 100 + 100 + 100 + 100 | − 400 | 0 |

The edge produces a positive value on its dark side and a negative value on its bright side. The edge lies where the result changes sign, at the **zero crossing** between rows 2 and 3. Flat regions give 0.

`np.zeros_like(matrix3)` creates an integer array, because `matrix3` was built from Python integers. This is important: the Laplacian produces negative values, so an unsigned `uint8` output would wrap −50 to 206.

### 5.11 The Laplacian as a kernel, manual and library

The same formula is a 3×3 kernel: weight 1 on the four neighbors, −4 on the center, 0 on the diagonals.

```python
laplacian_kernel = np.array([[0, 1, 0],
                             [1, -4, 1],
                             [0, 1, 0]])

laplacian_image_filter = np.zeros_like(matrix3)
for i in range(matrix3.shape[0]-2):
    for j in range(matrix3.shape[1]-2):
        laplacian_image_filter[i+1, j+1] = np.sum(laplacian_kernel * matrix3[i:i+3,j:j+3])
```

This is the section 5.6 loop without padding: window `[i:i+3, j:j+3]` is centered on `(i+1, j+1)`, so the result is written there. The output matches section 5.10 exactly, showing that the hand-written formula and the kernel are the same operation.

The library version gives a slightly different array:

```python
laplacian_image_filter = convolve(matrix3, laplacian_kernel)
```

```text
manual                              scipy convolve
[[  0,  0,  0,  0,  0,  0],         [[  0,  0,  0,  0,  0,  0],
 [  0,  0,  0,  0,  0,  0],          [  0,  0,  0,  0,  0,  0],
 [  0, 50, 50, 50, 50,  0],          [ 50, 50, 50, 50, 50, 50],
 [  0,-50,-50,-50,-50,  0],          [-50,-50,-50,-50,-50,-50],
 [  0,  0,  0,  0,  0,  0],          [  0,  0,  0,  0,  0,  0],
 [  0,  0,  0,  0,  0,  0]]          [  0,  0,  0,  0,  0,  0]]
```

The interior is identical. The difference is only the **border policy**: the manual loop leaves border pixels at 0, while `convolve` uses `mode='reflect'` by default and so calculates values at the border too. Since the Laplacian kernel is symmetric, flipping it for convolution changes nothing (section 5.4).

### 5.12 Sharpening with the Laplacian

On the image, the notebook computes the Laplacian and subtracts it:

```python
image_laplacian = convolve(image, laplacian_kernel)
sharp_image = image - image_laplacian
```

Using the step-edge numbers from section 5.10:

| Pixel | Original | Laplacian | Original − Laplacian |
| --- | --- | --- | --- |
| Last dark row | 50 | +50 | 0 (darker) |
| First bright row | 100 | −50 | 150 (brighter) |
| Flat region | 50 or 100 | 0 | unchanged |

The dark side becomes darker and the bright side brighter, so the edge contrast increases and the image looks sharper. Flat regions are unchanged.

The sign depends on the kernel. This kernel has a **negative** center, so it is subtracted. A kernel with a positive center (`[[0,-1,0],[-1,4,-1],[0,-1,0]]`) produces the opposite signs and is added instead. Using the wrong sign blurs the edges instead.

The result can fall below 0.0 or rise above 1.0. `plt.imshow` then rescales the display to the result's own minimum and maximum, which can make the whole picture look flatter. `np.clip(sharp_image, 0, 1)` and `vmin=0, vmax=1` keep the display on the same scale as the original. The notebook reloads `image` before this section and again before Sobel; the reloads are harmless because `image` was not modified.

### 5.13 Sobel edge detection

The Sobel filters estimate the first derivative in each direction, while smoothing slightly across the other direction:

```python
Sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])     # right column − left column
Sobel_y = np.array([[1, 2, 1], [0, 0, 0], [-1, -2, -1]])     # top row − bottom row
```

`Sobel_x` responds to change from left to right, which means **vertical** edges. `Sobel_y` responds to change from top to bottom, which means **horizontal** edges. The center row or column is weighted 2, so the pixels nearest the center count most.

On `matrix3` (section 5.10), every column is the same, so `G_x = 0`. At row 2, column 2, the window is rows 1–3:

```text
top row    50  50  50   × [ 1  2  1]  = 200
bottom row 100 100 100  × [-1 -2 -1] = -400
G_y = 200 - 400 = -200
```

The magnitude 200 marks the edge. Unlike the Laplacian, which produces a sign change, Sobel produces a strong single response on both rows next to the edge, so its edges look thicker.

The notebook computes both gradients in one loop and combines them:

```python
G_X_image = image.copy()
G_Y_image = image.copy()

for i in range(1, image.shape[0] - 1):
    for j in range(1, image.shape[1] - 1):
        G_X_image[i, j] = np.sum(image[i - 1:i + 2, j - 1:j + 2] * Sobel_x)
        G_Y_image[i, j] = np.sum(image[i - 1:i + 2, j - 1:j + 2] * Sobel_y)

Soble_image = np.abs(G_X_image) + np.abs(G_Y_image)
```

Here the window is written around the center directly, `[i-1:i+2, j-1:j+2]`, so no padding is used and the loops skip the outer rows and columns. The edge strength is approximated by `|G_x| + |G_y|`; the exact gradient magnitude is `sqrt(G_x² + G_y²)`. Both are large at edges and zero in flat regions.

**Corrections:**

- `image.copy()` leaves the original intensities in the border pixels, which the loop never overwrites. The final image then shows `2 × image` at its border instead of no edge. Use `np.zeros_like(image)` for gradient outputs.
- `Soble_image` should be spelled `Sobel_image`.
- The display `(Soble_image*100).astype(np.uint8)` scales by 100, but for a 0–1 image a single gradient can reach 4 and `|G_x| + |G_y|` can reach 6 (600 after scaling), while anything above 2.55 is already past 255. Converting floats above 255 to `uint8` does not saturate: the values wrap or become undefined, so strong edges can appear dark. Clip, or scale by the actual maximum:

```python
Sobel_image = np.abs(G_X_image) + np.abs(G_Y_image)
Sobel_display = Sobel_image / Sobel_image.max()        # 0.0 to 1.0
plt.imshow(Sobel_display, cmap='gray')
```

### 5.14 The library Sobel

```python
G_x = convolve(image, Sobel_x)
G_y = convolve(image, Sobel_y)
sobel = np.abs(G_x) + np.abs(G_y)
```

`convolve` flips each kernel before applying it (section 5.4). Flipping `Sobel_x` produces `-Sobel_x`, so the library gradients have the **opposite sign** to the manual ones. The absolute values remove that difference, and the interior magnitudes match. The borders differ because the library reflects the image while the manual loop skips the border. To obtain the same signs as the manual loop, use `scipy.ndimage.correlate`, which does not flip the kernel. scikit-image also provides `ski.filters.sobel(image)`, which uses a different normalization, so its values are on a different scale.

The `(sobel*100).astype(np.uint8)` display has the same wrapping problem as section 5.13.

### 5.15 Comparing the Lab 5 filters

| Filter | Kernel or rule | Linear? | Output in a flat region | Main use |
| --- | --- | --- | --- | --- |
| Average (box) | All weights `1/K²` | Yes | Unchanged | Blur, reduce fine noise |
| Median | Middle value of the sorted window | No | Unchanged | Remove salt-and-pepper noise, keep edges |
| Laplacian | Center −4, four neighbors +1 | Yes | 0 | Edges as zero crossings; sharpening |
| Sobel `x` / `y` | Weighted column/row difference | Yes | 0 | Edge strength and direction |

Smoothing kernels have weights that sum to 1, so brightness is preserved. Derivative kernels have weights that sum to 0, so flat regions become 0 and only changes remain. All filters in this lab keep the image size when the input is padded or the border is handled separately; the choice of border handling only affects pixels near the edge.

## Connections and revision questions

### How the five labs build on one another

| Foundational idea | Later use |
| --- | --- |
| Shared objects and mutation | Copy an image before independent edits |
| NumPy shapes | Allocate canvases, distinguish gray from RGB, and size filter outputs |
| Slicing | Crop, draw, select channels, extract shrinking blocks, and take filter windows |
| Loops | Replicate pixels, interpolate output positions, build mappings, and slide filters |
| Arithmetic and dtype conversion | Brightness, weighted averages, contrast stretching, and signed filter results |
| Functions | Reuse scaling, plotting, equalization, and matching |
| Array indexing | Apply histogram lookup tables to whole images |
| Block means (Lab 3 shrinking) | The average filter: the same mean, but for an overlapping window around every pixel |
| Pixel-only mappings (Lab 4) | Neighborhood filters (Lab 5): output depends on surrounding pixels too |

### Questions with short answers

1. **Why does `y = x` sometimes appear safe for numbers but affect both variables for lists?** Rebinding one name leaves the other binding alone; mutating a shared object is visible through both names.
2. **What is `image[20, 40, 1]` in an RGB image?** The green component at row 20 and column 40.
3. **How many rows does `image[100:300]` select?** 200, provided the source has enough rows.
4. **Why is `.copy()` needed before some edits?** Assignment and basic slices can share the original storage.
5. **Why can adding brightness make bright pixels dark?** `uint8` addition can wrap past 255.
6. **Does reshaping perform image resizing?** No. It rearranges array dimensions while retaining element count; it does not estimate new pixel values.
7. **Why does nearest-neighbor enlargement look blocky?** A single input value fills multiple output positions.
8. **What does block-average shrinking preserve locally?** The average intensity of each selected block, subject to output conversion.
9. **Why are bilinear weights useful?** They make nearby neighbors contribute more and combine the four corner values smoothly.
10. **What does a CDF value of 0.8 at intensity 150 mean?** About 80% of the counted pixels have intensity at most 150.
11. **Does equalization guarantee equal counts in every bin?** No, especially with discrete levels and repeated input values.
12. **Why can different-sized images be histogram-matched?** Their normalized distributions are compared, not pixel coordinates.
13. **How long is the valid correlation of a 7-element array with a 5-element filter?** `7 - 5 + 1 = 3`.
14. **How much padding keeps the size for a 5×5 filter?** `5 // 2 = 2` rows and columns on every side.
15. **What is the difference between correlation and convolution?** Convolution flips the kernel first; for a symmetric kernel they give the same result.
16. **Why does correlating an impulse give the filter backward?** As the window slides right, the single 1 meets earlier and earlier weights.
17. **Why is a median filter better than an average for salt-and-pepper noise?** Isolated extreme values sort to the ends of the window and are never selected, instead of being averaged into their neighbors.
18. **What does the Laplacian give in a flat region, and at an edge?** Zero in a flat region; a positive and a negative value on either side of an edge (a zero crossing).
19. **Why is the Laplacian subtracted to sharpen with the `[[0,1,0],[1,-4,1],[0,1,0]]` kernel?** Its center is negative, so subtracting darkens the dark side and brightens the bright side of each edge.
20. **Which Sobel filter detects vertical edges?** `Sobel_x`, because a vertical edge is a change from left to right.
21. **Why can `(x*100).astype(np.uint8)` show strong edges as dark?** Float values above 255 do not saturate when cast to `uint8`; clip or normalize first.

### What to check when code gives an unexpected image

Check the input shape, dtype, and value range first. Then verify row/column order, RGB versus BGR, shared storage, and which variable is actually being displayed. For manual algorithms, inspect one small numerical example before applying the operation to a full image. Restart the notebook to uncover accidental dependence on old variables or overwritten functions.

For filters, also check that the output array has the image's shape (not the padded shape), that every loop starts at the right index, that window `[i:i+k, j:j+k]` of the padded input is written to output `[i, j]`, and that signed results such as Laplacian or Sobel values are stored in a float or signed array and scaled before display.

## Notebook coverage map

This map includes all substantive sections of the five notebooks. Empty cells and repeated display-only cells introduce no additional algorithm, but their role is covered in the surrounding explanations.

| Notebook cells | Subject | Guide section |
| --- | --- | --- |
| Lab 1: 1-8 | Variables, reference behavior, mutability, object identity | 1.1-1.2 |
| Lab 1: 9-27 | Python data types and structures | 1.3 |
| Lab 1: 28-37 | Conditions, loops, functions | 1.4-1.6 |
| Lab 1: 38-61 | NumPy setup and array construction | 1.7-1.8 |
| Lab 1: 62-70 | Array dtypes | 1.9 |
| Lab 1: 71-85 | Indexing and slicing | 1.10 |
| Lab 1: 86-92 | Arithmetic and Boolean masks | 1.11 |
| Lab 2: 1-15 | Reading, displaying, inspecting, and casting | 2.1-2.2 |
| Lab 2: 16-24 | Brightness, channel edits, and crops | 2.3-2.5 |
| Lab 2: 25-31 | Noise and canvas drawing | 2.6-2.7 |
| Lab 2: 32-45 | Second image, colored bands, and plus sign | 2.8-2.9 |
| Lab 2: 46-53 | RGB splitting and recombination | 2.10 |
| Lab 2: 54-63 | OpenCV, downloading, Colab display, brightness | 2.11 |
| Lab 3: 1-9 | Nearest-neighbor enlargement | 3.1-3.3 |
| Lab 3: 10-11 | Crop and zoom | 3.4 |
| Lab 3: 12-16 | Block-average shrinking | 3.5 |
| Lab 3: 17-18 | Scalar bilinear interpolation | 3.6 |
| Lab 3: 19-22 | Image bilinear interpolation | 3.7 |
| Lab 4: 1-2 | Overview, imports, and plotting helper | 4.1-4.2 |
| Lab 4: 3-4 | Low-contrast input and contrast stretching | 4.3-4.4 |
| Lab 4: 5-6 | Histogram equalization | 4.5-4.7 |
| Lab 4: 7-9 | Histogram matching and comparison | 4.8-4.12 |
| Lab 5: 1-8 | Imports, impulse, filter, valid 1D correlation | 5.1-5.2 |
| Lab 5: 9-12 | Larger impulse; correlation reverses the filter | 5.3 |
| Lab 5: 13-16 | Convolution with the flipped filter | 5.4 |
| Lab 5: 17-22 | 1D padding and same-size output | 5.5 |
| Lab 5: 23-28 | 2D impulse, padding, random filter, 2D correlation | 5.6 |
| Lab 5: 29-34 | Gray image and 5×5 average filter | 5.7 |
| Lab 5: 35-39 | Salt-and-pepper image and manual median filter | 5.8 |
| Lab 5: 40-42 | `ski.filters.median` comparison | 5.9 |
| Lab 5: 43-48 | Laplacian by the four-neighbor formula on a step edge | 5.10 |
| Lab 5: 49-51 | Laplacian kernel, manual loop and `convolve` | 5.11 |
| Lab 5: 52-56 | Laplacian of an image and sharpening | 5.12 |
| Lab 5: 57-60 | Manual Sobel gradients and edge image | 5.13 |
| Lab 5: 61-62 | Library Sobel with `convolve` | 5.14 |

## Cell structure to copy for new tasks

The cell-by-cell layout of every lab, the code-writing style, the corrected algorithms, and fill-in templates for new tasks are in [tutorial.md](tutorial.md). Use that guide when writing a new task notebook.
