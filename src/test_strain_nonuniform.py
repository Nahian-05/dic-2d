"""
Task 5: Validate strain calculation on synthetic non-uniform strain.

Applies a parabolic displacement profile u(x,y) = alpha*(x-cx)^2,
giving analytical strain e_xx(x,y) = 2*alpha*(x-cx). Runs the full
pipeline and compares recovered strain against the linear ground truth.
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

    ref = cv2.imread("images/synthetic/speckle_medium.png", cv2.IMREAD_GRAYSCALE)
    H, W = ref.shape

    # parabolic displacement profile:
    # u(x, y) = alpha * (x - cx)^2, v(x, y) = 0
    # so e_xx(x, y) = 2 * alpha * (x - cx), e_yy = e_xy = 0
    # pick alpha so max e_xx (at x = 0 and x = W) is about 4%
    cx_img, cy_img = W / 2, H / 2
    alpha = 0.04 / W  # gives max strain of 2 * alpha * (W/2) = 0.04 * (W/W) = 0.04

    print(f"Setup: {W}x{H} image")
    print(f"Displacement:  u(x,y) = {alpha:.2e} * (x - {cx_img})^2")
    print(f"Analytical strain: e_xx(x,y) = {2*alpha:.2e} * (x - {cx_img})")
    print(f"Max e_xx at edges: {abs(2 * alpha * (W/2)) * 1e6:.0f} microstrain")

    # generate the deformed image via cv2.remap
    # remap needs "inverse maps": for each output pixel (x_out, y_out),
    # tell it which input pixel to sample. If u,v are the forward
    # displacements applied to the reference, then the pixel at (x_out, y_out)
    # in the deformed image came from (x_out - u, y_out - v) in the reference.
    y_grid, x_grid = np.indices((H, W), dtype=np.float32)
    u_field = alpha * (x_grid - cx_img) ** 2
    v_field = np.zeros_like(u_field)

    # inverse map: for deformed output at (x_out, y_out), source location is
    #   x_out - u, y_out - v (in reference)
    # but cv2.remap wants a forward "map_x[y_out, x_out] = source_x"
    map_x = x_grid - u_field
    map_y = y_grid - v_field
    deformed = cv2.remap(ref, map_x.astype(np.float32), map_y.astype(np.float32),
                          interpolation=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_REFLECT)

    # run DIC
    print("\nRunning sub-pixel DIC...")
    xs, ys, u, v, scores, converged = compute_displacement_field_subpixel_parallel(
        ref, deformed,
        half_subset=15, half_search=30, grid_step=20,
        max_iter=30, tol=1e-4
    )
    print(f"Convergence: {converged.sum()} / {converged.size} points ({100 * converged.mean():.1f}%)")

    # compute strain
    print("\nComputing strain (LSQ, window_half=2)...")
    exx, eyy, exy = compute_strain_lsq(xs, ys, u, v, window_half=2)

    # analytical strain field at grid points
    X_grid, Y_grid = np.meshgrid(xs, ys)
    exx_truth = 2 * alpha * (X_grid - cx_img)
    eyy_truth = np.zeros_like(exx_truth)
    exy_truth = np.zeros_like(exx_truth)

    exx_err = exx - exx_truth
    eyy_err = eyy - eyy_truth
    exy_err = exy - exy_truth

    # metrics
    print("\n" + "=" * 70)
    print("STRAIN VALIDATION vs analytical parabolic profile (microstrain)")
    print("=" * 70)
    print(f"{'Component':<12}{'Truth range':<24}{'Meas range':<24}{'Err std':<12}{'Err max abs'}")
    print("-" * 90)
    for name, meas, err, truth in [
        ("e_xx", exx, exx_err, exx_truth),
        ("e_yy", eyy, eyy_err, eyy_truth),
        ("e_xy", exy, exy_err, exy_truth),
    ]:
        truth_range = f"[{truth.min()*1e6:+.0f}, {truth.max()*1e6:+.0f}]"
        meas_range = f"[{meas.min()*1e6:+.0f}, {meas.max()*1e6:+.0f}]"
        print(f"{name:<12}{truth_range:<24}{meas_range:<24}"
              f"{err.std()*1e6:.1f}{'':<8}{np.abs(err).max()*1e6:.1f}")

    # plot the measured strain field
    plot_strain_field(
        xs, ys, exx, eyy, exy,
        title="Task 5: parabolic profile — measured strain",
        save_path="images/results/strain_nonuniform_measured.png",
        symmetric_scale=True
    )

    # plot the analytical truth for side-by-side reference
    plot_strain_field(
        xs, ys, exx_truth, eyy_truth, exy_truth,
        title="Task 5: parabolic profile — analytical truth",
        save_path="images/results/strain_nonuniform_truth.png",
        symmetric_scale=True
    )

    # plot 1D line profile through the middle (most informative single view)
    fig, ax = plt.subplots(1, 1, figsize=(10, 5))
    mid_row = len(ys) // 2
    ax.plot(xs, exx_truth[mid_row, :] * 1e6, 'k-', linewidth=2, label="Analytical truth")
    ax.plot(xs, exx[mid_row, :] * 1e6, 'ro-', markersize=4, linewidth=1, label="Measured (LSQ)")
    ax.set_xlabel("x (px)")
    ax.set_ylabel(r"$\varepsilon_{xx}$ (microstrain)")
    ax.set_title(f"Task 5: e_xx line profile at y = {ys[mid_row]}")
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig("images/results/strain_nonuniform_lineprofile.png", dpi=150, bbox_inches="tight")
    print("Saved: images/results/strain_nonuniform_lineprofile.png")
    plt.show()


if __name__ == "__main__":
    main()