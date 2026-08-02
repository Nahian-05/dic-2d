"""
Sanity check: first-order shape function warping.
"""

import numpy as np
import cv2
from dic_core import (
    build_interpolator,
    sample_subset_subpixel,
    warp_coordinates,
    initial_guess_from_integer,
    zncc,
    extract_subset
)

ref = cv2.imread("images/synthetic/speckle_medium.png", cv2.IMREAD_GRAYSCALE)
H, W = ref.shape

# TEST 1: identity shape function returns unwarped grid
cx, cy = 250, 200
half_size = 10
p_identity = np.zeros(6)
x_w, y_w = warp_coordinates(cx, cy, half_size, p_identity)

# expected: x_w[i, j] = cx + (j - half_size), y_w[i, j] = cy + (i - half_size)
offsets = np.arange(-half_size, half_size + 1)
dx_grid, dy_grid = np.meshgrid(offsets, offsets)
x_expected = cx + dx_grid
y_expected = cy + dy_grid
print(f"Test 1: identity warp")
print(f"  Max x error: {np.abs(x_w - x_expected).max():.2e}")
print(f"  Max y error: {np.abs(y_w - y_expected).max():.2e}")

# TEST 2: pure translation shape function
p_translate = np.array([5.0, 0.0, 0.0, 3.0, 0.0, 0.0])
x_w, y_w = warp_coordinates(cx, cy, half_size, p_translate)
print(f"\nTest 2: pure translation (u=5, v=3)")
print(f"  x centre: {x_w[half_size, half_size]:.3f}  (expected {cx + 5})")
print(f"  y centre: {y_w[half_size, half_size]:.3f}  (expected {cy + 3})")

# TEST 3: pure stretch shape function
# ux = 0.02 means 2% strain in x
# at the edge of subset (dx = half_size = 10), extra displacement = 0.02 * 10 = 0.2
p_stretch = np.array([0.0, 0.02, 0.0, 0.0, 0.0, 0.0])
x_w, y_w = warp_coordinates(cx, cy, half_size, p_stretch)
print(f"\nTest 3: pure stretch (ux=0.02)")
print(f"  x at right edge: {x_w[half_size, -1]:.3f}  (expected {cx + 10 + 0.2})")
print(f"  x at left edge:  {x_w[half_size, 0]:.3f}  (expected {cx - 10 - 0.2})")

# TEST 4: initial guess conversion
dx_int, dy_int = 7, -3
p0 = initial_guess_from_integer(dx_int, dy_int)
print(f"\nTest 4: initial guess from integer (7, -3)")
print(f"  p0 = {p0}")
print(f"  (should be [7, 0, 0, -3, 0, 0])")

# TEST 5: end-to-end sanity — build interp, sample with translation, verify ZNCC ~ 1
# for the reference against itself
interp = build_interpolator(ref)

f = extract_subset(ref, cx, cy, half_size)
g_identity = sample_subset_subpixel(interp, cx, cy, half_size, *p_identity)
score_identity = zncc(f, g_identity)
print(f"\nTest 5: ZNCC with identity shape function (self-match)")
print(f"  Score: {score_identity:.6f}  (expected close to 1.0)")