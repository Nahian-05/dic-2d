"""
Sanity check: bicubic spline interpolator.
"""

import numpy as np
import cv2
from dic_core import build_interpolator, sample_subset_subpixel

# load the medium-density speckle
ref = cv2.imread("images/synthetic/speckle_medium.png", cv2.IMREAD_GRAYSCALE)
print(f"Image shape: {ref.shape}, dtype: {ref.dtype}")

# build the interpolator
interp = build_interpolator(ref)
print("Interpolator built")

# TEST 1: interpolator must exactly reproduce integer pixel values
# pick some arbitrary integer pixel and check
cx, cy = 250, 200
integer_value = float(ref[cy, cx])
interpolated_value = interp(cy, cx, grid=False).item()
print(f"\nTest 1: integer pixel match")
print(f"  Direct pixel[{cy}, {cx}]:      {integer_value:.6f}")
print(f"  Interpolated at ({cx}, {cy}):  {interpolated_value:.6f}")
print(f"  Difference:                    {abs(integer_value - interpolated_value):.2e}")

# TEST 2: sample a subset with no shape function (pure translation-zero)
# should exactly reproduce the direct pixel extraction
half_size = 10
direct_subset = ref[cy - half_size : cy + half_size + 1,
                     cx - half_size : cx + half_size + 1].astype(np.float64)
interp_subset = sample_subset_subpixel(interp, cx, cy, half_size)
max_diff = np.abs(direct_subset - interp_subset).max()
print(f"\nTest 2: subset extraction match")
print(f"  Direct subset shape:       {direct_subset.shape}")
print(f"  Interpolated subset shape: {interp_subset.shape}")
print(f"  Max pixel difference:      {max_diff:.2e}")

# TEST 3: sub-pixel shift should give sensible interpolated values
# shift by 0.5 pixel in x, sample same location — should differ from integer sample
shifted = sample_subset_subpixel(interp, cx, cy, half_size, u=0.5)
diff_from_integer = np.abs(shifted - direct_subset).mean()
print(f"\nTest 3: sub-pixel shift")
print(f"  Mean intensity change from 0.5-px x-shift: {diff_from_integer:.3f}")
print(f"  (should be non-zero, typically 5-20 for speckle)")

# TEST 4: gradient sampling
# the gradient at a sharp edge should be large; at flat background, small
gx = interp(cy, cx, dx=1, grid=False).item()
gy_grad = interp(cy, cx, dy=1, grid=False).item()
print(f"\nTest 4: gradients at ({cx}, {cy})")
print(f"  dg/dx: {gx:.3f}")
print(f"  dg/dy: {gy_grad:.3f}")