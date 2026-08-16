"""
Sanity check: Newton-Raphson sub-pixel refinement.

Tests NR on known sub-pixel translations. The integer search from Week 3
rounds to the nearest pixel; NR should recover the true sub-pixel shift.
"""

import numpy as np
import cv2
from dic_core import (
    build_interpolator,
    initial_guess_from_integer,
    refine_subpixel_nr,
    search_integer_displacement
)

ref = cv2.imread("images/synthetic/speckle_medium.png", cv2.IMREAD_GRAYSCALE)
H, W = ref.shape

# create a deformed image with a KNOWN sub-pixel translation using bicubic warp
# using affine warp gives us ground-truth control at sub-pixel precision
def apply_known_translation(image, tx, ty):
    """Shift image by (tx, ty) using bicubic interpolation."""
    M = np.array([[1.0, 0.0, tx],
                   [0.0, 1.0, ty]], dtype=np.float32)
    return cv2.warpAffine(image, M, (image.shape[1], image.shape[0]),
                           flags=cv2.INTER_CUBIC,
                           borderMode=cv2.BORDER_REFLECT)

# test cases: various sub-pixel translations
test_shifts = [
    (5.000, 3.000),   # exact integer — should be recovered exactly
    (5.500, 3.500),   # half-pixel
    (5.234, 3.891),   # arbitrary sub-pixel
    (-2.347, 4.126),  # negative and sub-pixel
    (0.100, 0.100),   # tiny displacement
]

# test at a fixed subset location
cx, cy = 250, 200
half_subset = 15
half_search = 10

print(f"{'True (tx, ty)':<25}{'Integer guess':<20}{'NR result':<30}{'Error':<20}{'Iter':<6}{'Conv'}")
print("-" * 120)

for tx, ty in test_shifts:
    # create deformed image with known sub-pixel shift
    deformed = apply_known_translation(ref, tx, ty)

    # step 1: integer-pixel search (from Week 3)
    dx_int, dy_int, _ = search_integer_displacement(
        ref, deformed, cx, cy,
        half_subset=half_subset, half_search=half_search
    )

    # step 2: build interpolator on deformed image
    interp = build_interpolator(deformed)

    # step 3: NR refinement
    p0 = initial_guess_from_integer(dx_int, dy_int)
    p_refined, score, n_iter, converged = refine_subpixel_nr(
        ref, interp, cx, cy, p0, half_subset,
        max_iter=30, tol=1e-4
    )

    u_recovered = p_refined[0]
    v_recovered = p_refined[3]
    err_u = u_recovered - tx
    err_v = v_recovered - ty

    print(f"({tx:+.3f}, {ty:+.3f}){' ':>6}"
          f"({dx_int:+d}, {dy_int:+d}){' ':>8}"
          f"({u_recovered:+.4f}, {v_recovered:+.4f}){' ':>6}"
          f"({err_u:+.4f}, {err_v:+.4f}){' ':>2}"
          f"{n_iter:<6}{converged}")

print("\nExpected: errors well below 0.05 px for all cases")