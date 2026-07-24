"""
Sanity check: full-field displacement on a known uniform stretch.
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

# apply uniform stretch: 2% strain in x, 0% strain in y
# use an affine warp anchored at the image centre so displacement is symmetric
strain_x = 0.02
strain_y = 0.00
cx, cy = W / 2, H / 2

# affine matrix for (x, y) -> ((1+eps_x)*(x - cx) + cx, (1+eps_y)*(y - cy) + cy)
# cv2 uses inverse mapping by default with WARP_INVERSE_MAP flag, but by default
# it uses forward mapping via M applied to input coords
M = np.array([
    [1 + strain_x, 0,            -strain_x * cx],
    [0,            1 + strain_y, -strain_y * cy]
], dtype=np.float32)

deformed = cv2.warpAffine(ref, M, (W, H),
                           flags=cv2.INTER_CUBIC,
                           borderMode=cv2.BORDER_REFLECT)

print(f"Image: {W}x{H}, stretch: {strain_x*100:.1f}% in x, {strain_y*100:.1f}% in y")

# max displacement: at x = W (250 px from centre), u = 250 * 0.02 = 5 px
xs, ys, u, v, scores = compute_displacement_field(
    ref, deformed,
    half_subset=15,
    half_search=15,
    grid_step=20
)

print(f"\nu range: [{u.min():.2f}, {u.max():.2f}] px")
print(f"v range: [{v.min():.2f}, {v.max():.2f}] px")
print(f"Mean ZNCC: {scores.mean():.3f}")

# analytical comparison: for uniform stretch about (cx, cy):
#   u(x, y) = strain_x * (x - cx)
#   v(x, y) = strain_y * (y - cy)
X, Y = np.meshgrid(xs, ys)
u_analytical = strain_x * (X - cx)
v_analytical = strain_y * (Y - cy)

u_err = u - u_analytical
v_err = v - v_analytical
print(f"\nu error: mean {u_err.mean():.3f}, std {u_err.std():.3f}, max abs {np.abs(u_err).max():.3f}")
print(f"v error: mean {v_err.mean():.3f}, std {v_err.std():.3f}, max abs {np.abs(v_err).max():.3f}")

# visualise
plot_displacement_field(
    xs, ys, u, v, scores,
    ref_image=ref,
    title=f"Uniform stretch: {strain_x*100:.1f}% strain in x",
    save_path="images/results/stretch_field.png"
)