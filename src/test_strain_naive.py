"""
Task 1 sanity check: naive strain calculation on Week 3 stretch test.

Recomputes the sub-pixel displacement field for the 2% stretch case
and applies naive central-difference differentiation. Expected:
epsilon_xx ~ 0.02 everywhere, others ~ 0.
"""

import os
import numpy as np
import cv2
import matplotlib.pyplot as plt


def main():
    from dic_core import (
        compute_displacement_field_subpixel_parallel,
        compute_strain_naive
    )

    os.makedirs("images/results", exist_ok=True)

    # regenerate the Week 3 stretch test case: 2% strain in x, 0% in y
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

    print(f"Image: {W}x{H}, stretch: {strain_x*100:.1f}% in x")

    # sub-pixel displacement field
    print("\nComputing sub-pixel displacement field...")
    xs, ys, u, v, scores, converged = compute_displacement_field_subpixel_parallel(
        ref, deformed,
        half_subset=15, half_search=15, grid_step=20,
        max_iter=30, tol=1e-4
    )
    print(f"Convergence: {converged.sum()} / {converged.size} points")

    # strain by naive differentiation
    print("\nComputing naive strain field...")
    exx, eyy, exy = compute_strain_naive(xs, ys, u, v)

    # error metrics vs analytical ground truth
    exx_analytical = strain_x
    eyy_analytical = strain_y
    exy_analytical = 0.0

    print(f"\n{'Component':<12}{'Measured mean':<18}{'Measured std':<18}{'True value':<14}{'Max abs err'}")
    print("-" * 80)
    print(f"{'exx':<12}{exx.mean():+.6f}{'':<10}{exx.std():.6f}{'':<10}{exx_analytical:+.6f}    {np.abs(exx - exx_analytical).max():.6f}")
    print(f"{'eyy':<12}{eyy.mean():+.6f}{'':<10}{eyy.std():.6f}{'':<10}{eyy_analytical:+.6f}    {np.abs(eyy - eyy_analytical).max():.6f}")
    print(f"{'exy':<12}{exy.mean():+.6f}{'':<10}{exy.std():.6f}{'':<10}{exy_analytical:+.6f}    {np.abs(exy - exy_analytical).max():.6f}")

    # quick visualisation (proper strain plotter comes in Task 3)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    for ax, field, name, expected in zip(axes,
                                          [exx, eyy, exy],
                                          ["exx", "eyy", "exy"],
                                          [strain_x, strain_y, 0.0]):
        vmax = max(abs(field.min()), abs(field.max()), 1e-6)
        im = ax.imshow(field, cmap="RdBu_r",
                        extent=[xs.min(), xs.max(), ys.max(), ys.min()],
                        vmin=-vmax, vmax=vmax, aspect="equal")
        ax.set_title(f"{name} (expected {expected:+.3f})")
        ax.set_xlabel("x (px)")
        ax.set_ylabel("y (px)")
        plt.colorbar(im, ax=ax, fraction=0.046)

    fig.suptitle("Task 1: Naive strain (central differences) - expect noise", fontsize=14)
    plt.tight_layout()
    plt.savefig("images/results/strain_naive.png", dpi=150, bbox_inches="tight")
    print("\nSaved: images/results/strain_naive.png")
    plt.show()


if __name__ == "__main__":
    main()