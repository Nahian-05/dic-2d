"""
Sanity check: full-field displacement on a known rigid translation.
"""

import numpy as np
import cv2
from dic_core import compute_displacement_field
import os
os.makedirs("images/results", exist_ok=True)

print("Script started")

# load the medium-density speckle from Week 1
ref = cv2.imread("images/synthetic/speckle_medium.png", cv2.IMREAD_GRAYSCALE)
print(f"Image loaded: {ref is not None}")
if ref is None:
    print("ERROR: image failed to load. Check the path.")
    exit(1)
print(f"Image shape: {ref.shape}, dtype: {ref.dtype}")

# make a deformed image by shifting the reference 5 px right, 3 px down
shift_x, shift_y = 5, 3
deformed = np.roll(ref, shift=(shift_y, shift_x), axis=(0, 1))
print("Deformed image created")

# run the field solver
print("Starting compute_displacement_field...")
xs, ys, u, v, scores = compute_displacement_field(
    ref, deformed,
    half_subset=10,
    half_search=15,
    grid_step=20
)
print("Compute finished")

print(f"\nMean u: {u.mean():.3f}  (expected {shift_x})")
print(f"Mean v: {v.mean():.3f}  (expected {shift_y})")
print(f"Std u: {u.std():.3f}  (expected ~0)")
print(f"Std v: {v.std():.3f}  (expected ~0)")
print(f"Mean ZNCC: {scores.mean():.3f}  (expected > 0.95)")
print(f"Grid shape: {u.shape}")

# visualise the result
from visualise import plot_displacement_field
plot_displacement_field(
    xs, ys, u, v, scores,
    ref_image=ref,
    title=f"Rigid translation ({shift_x}, {shift_y}) px",
    save_path="images/results/translation_field.png"
)