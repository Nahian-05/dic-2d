"""
Sanity check: full-field displacement on a known rigid rotation.
"""

import os
import numpy as np
import cv2
from dic_core import compute_displacement_field
from visualise import plot_displacement_field

os.makedirs("images/results", exist_ok=True)

# load the medium-density speckle
ref = cv2.imread("images/synthetic/speckle_medium.png", cv2.IMREAD_GRAYSCALE)
H, W = ref.shape

# rotate the reference by a known angle about the image centre
angle_deg = 2.0
centre = (W / 2, H / 2)
M = cv2.getRotationMatrix2D(centre, angle_deg, scale=1.0)
deformed = cv2.warpAffine(ref, M, (W, H),
                           flags=cv2.INTER_CUBIC,
                           borderMode=cv2.BORDER_REFLECT)

print(f"Image: {W}x{H}, rotation: {angle_deg} deg about ({centre[0]}, {centre[1]})")

# run the field solver
# rotation of 2 deg over a 250 px radius gives max displacement ~ 250*sin(2 deg) ~ 8.7 px
# so half_search = 15 is safe
xs, ys, u, v, scores = compute_displacement_field(
    ref, deformed,
    half_subset=15,
    half_search=15,
    grid_step=20
)

print(f"\nu range: [{u.min():.2f}, {u.max():.2f}] px")
print(f"v range: [{v.min():.2f}, {v.max():.2f}] px")
print(f"Mean u: {u.mean():.3f}  (expected ~0 for rotation about centre)")
print(f"Mean v: {v.mean():.3f}  (expected ~0)")
print(f"Mean ZNCC: {scores.mean():.3f}")

# analytical comparison: for pure rotation by theta about (cx, cy),
# displacement at (x, y) is:
#   u = (x - cx) * (cos(theta) - 1) - (y - cy) * sin(theta)
#   v = (x - cx) * sin(theta) + (y - cy) * (cos(theta) - 1)
theta = np.deg2rad(angle_deg)
X, Y = np.meshgrid(xs, ys)
u_analytical = (X - centre[0]) * (np.cos(theta) - 1) - (Y - centre[1]) * np.sin(theta)
v_analytical = (X - centre[0]) * np.sin(theta) + (Y - centre[1]) * (np.cos(theta) - 1)

# error metrics
u_err = u - u_analytical
v_err = v - v_analytical
print(f"\nu error: mean {u_err.mean():.3f}, std {u_err.std():.3f}, max abs {np.abs(u_err).max():.3f}")
print(f"v error: mean {v_err.mean():.3f}, std {v_err.std():.3f}, max abs {np.abs(v_err).max():.3f}")

# visualise
plot_displacement_field(
    xs, ys, u, v, scores,
    ref_image=ref,
    title=f"Rigid rotation {angle_deg} deg about image centre",
    save_path="images/results/rotation_field.png"
)