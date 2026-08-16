"""
Task 2 sanity check: local least-squares strain calculation vs naive baseline.

Runs the same 2% stretch test as Task 1, computes strain both ways,
and shows the noise reduction from the least-squares method.
"""

import os
import numpy as np
import cv2
import matplotlib.pyplot as plt


def main():
    from dic_core import (
        compute_displacement_field_subpixel_parallel,
        compute_strain_naive,
        compute_strain_lsq
    )

    os.makedirs("images/results", exist_ok=True)

    # regenerate the Week 3 stretch test case
    ref = cv2.imread("images/synthetic/speckle_medium.png", cv2.IMREAD_GRAYSCALE)
    H, W = ref.shape

    strain_x = 0.02
    strain_y = 0.00
    cx, cy = W / 2, H / 2

    M = np.array([
        [1 + strain_x, 0,            -strain_x * cx],
        [0,            1 + strain_y, -strain_y * cy]
    ], dtype=np.float32)

    deformed = cv2.warpAffine(ref, M, (W, H),
                               flags=cv2.INTER_CUBIC,
                               borderMode=cv2.BORDER_REFLECT)

    print("Computing sub-pixel displacement field...")
    xs, ys, u, v, scores, converged = compute_displacement_field_subpixel_parallel(
        ref, deformed,
        half_subset=15, half_search=15, grid_step=20,
        max_iter=30, tol=1e-4
    )
    print(f"Convergence: {converged.sum()} / {converged.size} points")

    # compute strain both ways
    print("\nComputing NAIVE strain...")
    exx_naive, eyy_naive, exy_naive = compute_strain_naive(xs, ys, u, v)

    print("Computing LSQ strain (window_half=2)...")
    exx_lsq, eyy_lsq, exy_lsq = compute_strain_lsq(xs, ys, u, v, window_half=2)

    # comparison table
    truth = {"exx": strain_x, "eyy": strain_y, "exy": 0.0}
    print(f"\n{'':<10}{'NAIVE mean':<14}{'NAIVE std':<14}{'LSQ mean':<14}{'LSQ std':<14}{'noise ratio'}")
    print("-" * 90)
    for name, naive, lsq in [("exx", exx_naive, exx_lsq),
                              ("eyy", eyy_naive, eyy_lsq),
                              ("exy", exy_naive, exy_lsq)]:
        ratio = naive.std() / lsq.std() if lsq.std() > 0 else float("inf")
        print(f"{name:<10}{naive.mean():+.6f}    {naive.std():.6f}    "
              f"{lsq.mean():+.6f}    {lsq.std():.6f}    {ratio:.1f}x")

   # visualise LSQ result with the new plotter
    from visualise import plot_strain_field
    plot_strain_field(
        xs, ys, exx_lsq, eyy_lsq, exy_lsq,
        title=f"LSQ strain (window_half=2): 2% x-stretch",
        save_path="images/results/strain_lsq_field.png",
        symmetric_scale=False  # so we can see detail in eyy/exy despite tiny magnitudes
    )


if __name__ == "__main__":
    main()