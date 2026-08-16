"""
Task 4: Validate strain calculation on synthetic uniform stretch.

Applies a known 2% uniform x-stretch, runs the full pipeline:
sub-pixel displacement -> LSQ strain -> compare to analytical truth.
"""

import os
import numpy as np
import cv2
import matplotlib.pyplot as plt


def main():
    from dic_core import (
        compute_displacement_field_subpixel_parallel,
        compute_strain_lsq
    )
    from visualise import plot_strain_field

    os.makedirs("images/results", exist_ok=True)

    # setup: 2% uniform x-stretch
    ref = cv2.imread("images/synthetic/speckle_medium.png", cv2.IMREAD_GRAYSCALE)
    H, W = ref.shape

    strain_x_truth = 0.02
    strain_y_truth = 0.00
    cx_img, cy_img = W / 2, H / 2

    M = np.array([
        [1 + strain_x_truth, 0,                  -strain_x_truth * cx_img],
        [0,                  1 + strain_y_truth, -strain_y_truth * cy_img]
    ], dtype=np.float32)

    deformed = cv2.warpAffine(ref, M, (W, H),
                               flags=cv2.INTER_CUBIC,
                               borderMode=cv2.BORDER_REFLECT)

    print(f"Setup: {W}x{H} image, imposed strain e_xx = {strain_x_truth:.4f} ({strain_x_truth*1e6:.0f} microstrain)")

    # displacement field
    print("\nRunning sub-pixel DIC...")
    xs, ys, u, v, scores, converged = compute_displacement_field_subpixel_parallel(
        ref, deformed,
        half_subset=15, half_search=15, grid_step=20,
        max_iter=30, tol=1e-4
    )
    print(f"Convergence: {converged.sum()} / {converged.size} points ({100 * converged.mean():.1f}%)")

    # strain field via LSQ
    print("\nComputing strain (LSQ, window_half=2)...")
    exx, eyy, exy = compute_strain_lsq(xs, ys, u, v, window_half=2)

    # error analysis vs analytical truth
    exx_err = exx - strain_x_truth
    eyy_err = eyy - strain_y_truth
    exy_err = exy - 0.0

    print("\n" + "=" * 70)
    print("STRAIN VALIDATION vs analytical truth (in microstrain)")
    print("=" * 70)
    print(f"{'Component':<12}{'Truth':<12}{'Measured mean':<18}{'Err mean':<14}{'Err std':<14}{'Err max abs'}")
    print("-" * 90)
    for name, meas, err, truth in [
        ("e_xx", exx, exx_err, strain_x_truth),
        ("e_yy", eyy, eyy_err, strain_y_truth),
        ("e_xy", exy, exy_err, 0.0),
    ]:
        print(f"{name:<12}{truth*1e6:+.0f}{'':<7}{meas.mean()*1e6:+.1f}{'':<11}"
              f"{err.mean()*1e6:+.1f}{'':<8}{err.std()*1e6:.1f}{'':<9}{np.abs(err).max()*1e6:.1f}")

    # plot the strain field itself
    plot_strain_field(
        xs, ys, exx, eyy, exy,
        title=f"Task 4: uniform x-stretch validation ({strain_x_truth*100:.1f}%)",
        save_path="images/results/strain_uniform_field.png",
        symmetric_scale=True
    )

    # plot the ERROR field so we can see where the algorithm is inaccurate
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for ax, err, label in zip(
        axes,
        [exx_err * 1e6, eyy_err * 1e6, exy_err * 1e6],
        [r"$\varepsilon_{xx}$ error", r"$\varepsilon_{yy}$ error", r"$\varepsilon_{xy}$ error"]
    ):
        vmax = max(abs(err.min()), abs(err.max()), 1.0)
        im = ax.imshow(err, cmap="RdBu_r",
                        extent=[xs.min(), xs.max(), ys.max(), ys.min()],
                        vmin=-vmax, vmax=vmax, aspect="equal")
        ax.set_title(f"{label} (microstrain)")
        ax.set_xlabel("x (px)")
        ax.set_ylabel("y (px)")
        plt.colorbar(im, ax=ax, fraction=0.046)

    fig.suptitle("Task 4: strain error vs analytical truth", fontsize=14)
    plt.tight_layout()
    plt.savefig("images/results/strain_uniform_error.png", dpi=150, bbox_inches="tight")
    print("Saved: images/results/strain_uniform_error.png")
    plt.show()


if __name__ == "__main__":
    main()