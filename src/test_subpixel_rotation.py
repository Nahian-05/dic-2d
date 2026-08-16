"""
Task 5: Validate sub-pixel refinement against the Week 3 rotation test.
"""

import os
import time
import numpy as np
import cv2


def main():
    from dic_core import (
        compute_displacement_field,
        compute_displacement_field_subpixel_parallel
    )
    from visualise import plot_displacement_field

    os.makedirs("images/results", exist_ok=True)

    ref = cv2.imread("images/synthetic/speckle_medium.png", cv2.IMREAD_GRAYSCALE)
    H, W = ref.shape

    angle_deg = 2.0
    centre = (W / 2, H / 2)
    M = cv2.getRotationMatrix2D(centre, angle_deg, scale=1.0)
    deformed = cv2.warpAffine(ref, M, (W, H),
                               flags=cv2.INTER_CUBIC,
                               borderMode=cv2.BORDER_REFLECT)

    theta = np.deg2rad(angle_deg)

    print("=" * 60)
    print("INTEGER-PIXEL run (Week 3 baseline)")
    print("=" * 60)

    t0 = time.perf_counter()
    xs_i, ys_i, u_i, v_i, scores_i = compute_displacement_field(
        ref, deformed,
        half_subset=15, half_search=15, grid_step=20
    )
    t_integer = time.perf_counter() - t0

    X_i, Y_i = np.meshgrid(xs_i, ys_i)
    u_analytical_i = (X_i - centre[0]) * (np.cos(theta) - 1) + (Y_i - centre[1]) * np.sin(theta)
    v_analytical_i = -(X_i - centre[0]) * np.sin(theta) + (Y_i - centre[1]) * (np.cos(theta) - 1)

    u_err_i = u_i - u_analytical_i
    v_err_i = v_i - v_analytical_i

    print(f"\nTime: {t_integer:.2f} s")
    print(f"u error: mean {u_err_i.mean():+.4f}, std {u_err_i.std():.4f}, max abs {np.abs(u_err_i).max():.4f} px")
    print(f"v error: mean {v_err_i.mean():+.4f}, std {v_err_i.std():.4f}, max abs {np.abs(v_err_i).max():.4f} px")

    print("\n" + "=" * 60)
    print("SUB-PIXEL run (Week 4 with Newton-Raphson)")
    print("=" * 60)

    t0 = time.perf_counter()
    xs_s, ys_s, u_s, v_s, scores_s, converged_s = compute_displacement_field_subpixel_parallel(
        ref, deformed,
        half_subset=15, half_search=15, grid_step=20,
        max_iter=30, tol=1e-4
    )
    t_subpixel = time.perf_counter() - t0

    X_s, Y_s = np.meshgrid(xs_s, ys_s)
    u_analytical_s = (X_s - centre[0]) * (np.cos(theta) - 1) + (Y_s - centre[1]) * np.sin(theta)
    v_analytical_s = -(X_s - centre[0]) * np.sin(theta) + (Y_s - centre[1]) * (np.cos(theta) - 1)

    u_err_s = u_s - u_analytical_s
    v_err_s = v_s - v_analytical_s

    print(f"\nTime: {t_subpixel:.2f} s")
    print(f"Convergence: {converged_s.sum()} / {converged_s.size} points converged")
    print(f"u error: mean {u_err_s.mean():+.4f}, std {u_err_s.std():.4f}, max abs {np.abs(u_err_s).max():.4f} px")
    print(f"v error: mean {v_err_s.mean():+.4f}, std {v_err_s.std():.4f}, max abs {np.abs(v_err_s).max():.4f} px")

    print("\n" + "=" * 60)
    print("ACCURACY IMPROVEMENT")
    print("=" * 60)
    int_max = max(np.abs(u_err_i).max(), np.abs(v_err_i).max())
    sub_max = max(np.abs(u_err_s).max(), np.abs(v_err_s).max())
    print(f"Integer max error:  {int_max:.4f} px")
    print(f"Subpixel max error: {sub_max:.4f} px")
    print(f"Improvement factor: {int_max / sub_max:.1f}x")
    # DIAGNOSTIC: check a single point manually
    # pick a point at the far right of the grid, mid-height
    i_test = len(ys_s) // 2  # middle row
    j_test = len(xs_s) - 3   # near right edge
    cx_test = xs_s[j_test]
    cy_test = ys_s[i_test]

    print("\n" + "=" * 60)
    print("DIAGNOSTIC: single-point check")
    print("=" * 60)
    print(f"Test point: ({cx_test}, {cy_test})")
    print(f"Distance from centre: dx = {cx_test - centre[0]:+.1f}, dy = {cy_test - centre[1]:+.1f}")

    # analytical prediction
    dx_from_c = cx_test - centre[0]
    dy_from_c = cy_test - centre[1]
    u_pred = dx_from_c * (np.cos(theta) - 1) - dy_from_c * np.sin(theta)
    v_pred = dx_from_c * np.sin(theta) + dy_from_c * (np.cos(theta) - 1)
    print(f"Analytical u, v:  ({u_pred:+.3f}, {v_pred:+.3f})")
    print(f"Measured u, v:    ({u_s[i_test, j_test]:+.3f}, {v_s[i_test, j_test]:+.3f})")

    # what would the OPPOSITE sign convention give?
    u_alt = -u_pred
    v_alt = -v_pred
    print(f"Sign-flipped u, v:({u_alt:+.3f}, {v_alt:+.3f})")

    plot_displacement_field(
        xs_s, ys_s, u_s, v_s, scores_s,
        ref_image=ref,
        title=f"Sub-pixel DIC: rotation {angle_deg} deg",
        save_path="images/results/subpixel_rotation.png"
    )

if __name__ == "__main__":
    main()
