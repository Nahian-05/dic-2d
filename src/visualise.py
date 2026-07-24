"""
Visualisation utilities for DIC displacement and strain fields.
"""

import numpy as np
import matplotlib.pyplot as plt


def plot_displacement_field(xs, ys, u, v, scores=None,
                             ref_image=None, title="Displacement field",
                             save_path=None):
    """
    Plot u and v displacement heatmaps side by side, plus a quiver overlay.

    Parameters
    ----------
    xs, ys : np.ndarray
        1D arrays of grid coordinates from compute_displacement_field.
    u, v : np.ndarray
        2D arrays of x and y displacements.
    scores : np.ndarray or None
        2D array of ZNCC scores. If given, adds a third panel.
    ref_image : np.ndarray or None
        Reference image to underlay behind the quiver plot.
    title : str
        Overall figure title.
    save_path : str or None
        If given, saves the figure to this path.
    """
    # decide how many panels: u, v, quiver, and optionally scores
    n_panels = 4 if scores is not None else 3
    fig, axes = plt.subplots(1, n_panels, figsize=(5 * n_panels, 5))

   # panel 1: u displacement heatmap
    u_max = max(abs(u.min()), abs(u.max()), 1e-6)
    im0 = axes[0].imshow(u, extent=[xs.min(), xs.max(), ys.max(), ys.min()],
                          cmap="RdBu_r", aspect="equal",
                          vmin=-u_max, vmax=u_max)
    axes[0].set_title("u (x-displacement, px)")
    axes[0].set_xlabel("x (px)")
    axes[0].set_ylabel("y (px)")
    plt.colorbar(im0, ax=axes[0], fraction=0.046)

    # panel 2: v displacement heatmap
    v_max = max(abs(v.min()), abs(v.max()), 1e-6)
    im1 = axes[1].imshow(v, extent=[xs.min(), xs.max(), ys.max(), ys.min()],
                          cmap="RdBu_r", aspect="equal",
                          vmin=-v_max, vmax=v_max)
    axes[1].set_title("v (y-displacement, px)")
    axes[1].set_xlabel("x (px)")
    axes[1].set_ylabel("y (px)")
    plt.colorbar(im1, ax=axes[1], fraction=0.046)

    # panel 3: quiver plot on top of the reference image
    if ref_image is not None:
        axes[2].imshow(ref_image, cmap="gray")
    X, Y = np.meshgrid(xs, ys)
    # skip factor keeps the quiver readable when grid is dense
    skip = max(1, len(xs) // 25)
    axes[2].quiver(X[::skip, ::skip], Y[::skip, ::skip],
                    u[::skip, ::skip], v[::skip, ::skip],
                    color="red", angles="xy", scale_units="xy", scale=1)
    axes[2].set_title("Displacement vectors")
    axes[2].set_xlabel("x (px)")
    axes[2].set_ylabel("y (px)")
    axes[2].set_aspect("equal")

    # panel 4: correlation quality (only if scores given)
    if scores is not None:
        im3 = axes[3].imshow(scores, extent=[xs.min(), xs.max(), ys.max(), ys.min()],
                              cmap="viridis", aspect="equal", vmin=0, vmax=1)
        axes[3].set_title("ZNCC score")
        axes[3].set_xlabel("x (px)")
        axes[3].set_ylabel("y (px)")
        plt.colorbar(im3, ax=axes[3], fraction=0.046)

    fig.suptitle(title, fontsize=14)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {save_path}")

    plt.show()