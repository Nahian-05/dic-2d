"""
Core DIC engine — integer-pixel ZNCC matching.

Implements Zero-mean Normalized Cross-Correlation (ZNCC) for
finding subset displacements between reference and deformed images.
"""

import numpy as np


def extract_subset(image, cx, cy, half_size):
    """
    Extract a square subset from an image centred at (cx, cy).

    Parameters
    ----------
    image : np.ndarray
        Greyscale image (2D array).
    cx : int
        Centre x coordinate (column).
    cy : int
        Centre y coordinate (row).
    half_size : int
        Half the subset side length. Full subset is (2*half_size+1) square.

    Returns
    -------
    subset : np.ndarray
        Extracted pixel patch as float64.
    """
    subset = image[cy - half_size : cy + half_size + 1,
                   cx - half_size : cx + half_size + 1]
    return subset.astype(np.float64)


def zncc(f, g):
    """
    Compute the ZNCC score between two same-sized patches.

    Parameters
    ----------
    f : np.ndarray
        Reference subset (2D).
    g : np.ndarray
        Candidate subset (2D), same shape as f.

    Returns
    -------
    score : float
        Correlation coefficient in range [-1, 1].
    """
    f_tilde = f - f.mean()
    g_tilde = g - g.mean()

    numerator = np.sum(f_tilde * g_tilde)
    denominator = np.sqrt(np.sum(f_tilde**2) * np.sum(g_tilde**2))

    if denominator == 0:
        return 0.0

    return numerator / denominator


def search_integer_displacement(ref_image, def_image, cx, cy,
                                 half_subset=10, half_search=20):
    """
    Find the integer-pixel displacement of a subset between two images.
    """
    f = extract_subset(ref_image, cx, cy, half_subset)

    best_score = -1.0
    dx, dy = 0, 0

    for trial_dy in range(-half_search, half_search + 1):
        for trial_dx in range(-half_search, half_search + 1):
            gx = cx + trial_dx
            gy = cy + trial_dy

            if (gy - half_subset < 0 or gy + half_subset >= def_image.shape[0] or
                gx - half_subset < 0 or gx + half_subset >= def_image.shape[1]):
                continue

            g = extract_subset(def_image, gx, gy, half_subset)
            score = zncc(f, g)

            if score > best_score:
                best_score = score
                dx = trial_dx
                dy = trial_dy

    return dx, dy, best_score


def compute_displacement_field(ref_image, def_image,
                                half_subset=10, half_search=20,
                                grid_step=10, margin=None):
    """
    Compute the full-field integer-pixel displacement between two images.

    Lays a regular grid of points across the reference image and runs
    integer-pixel ZNCC matching at each grid point.

    Returns
    -------
    xs, ys : np.ndarray
        1D arrays of grid coordinates.
    u, v : np.ndarray
        2D arrays of x and y displacements.
    scores : np.ndarray
        2D array of ZNCC scores.
    """
    H, W = ref_image.shape

    if margin is None:
        margin = half_subset + half_search

    xs = np.arange(margin, W - margin, grid_step)
    ys = np.arange(margin, H - margin, grid_step)

    u = np.zeros((len(ys), len(xs)), dtype=np.float64)
    v = np.zeros((len(ys), len(xs)), dtype=np.float64)
    scores = np.zeros((len(ys), len(xs)), dtype=np.float64)

    for i, cy in enumerate(ys):
        for j, cx in enumerate(xs):
            dx, dy, score = search_integer_displacement(
                ref_image, def_image, cx, cy,
                half_subset=half_subset,
                half_search=half_search
            )
            u[i, j] = dx
            v[i, j] = dy
            scores[i, j] = score

        print(f"row {i+1}/{len(ys)} done")

    return xs, ys, u, v, scores


def _process_single_point(args):
    """
    Worker function for parallel grid processing.

    Must be at module level so multiprocessing can pickle it.
    """
    ref_image, def_image, cx, cy, half_subset, half_search = args
    dx, dy, score = search_integer_displacement(
        ref_image, def_image, cx, cy,
        half_subset=half_subset,
        half_search=half_search
    )
    return dx, dy, score


def compute_displacement_field_parallel(ref_image, def_image,
                                          half_subset=10, half_search=20,
                                          grid_step=10, margin=None,
                                          n_workers=None):
    """
    Parallel version of compute_displacement_field using multiprocessing.
    """
    import multiprocessing as mp
    import os

    H, W = ref_image.shape

    if margin is None:
        margin = half_subset + half_search
    if n_workers is None:
        n_workers = os.cpu_count()

    xs = np.arange(margin, W - margin, grid_step)
    ys = np.arange(margin, H - margin, grid_step)

    tasks = []
    for cy in ys:
        for cx in xs:
            tasks.append((ref_image, def_image, cx, cy, half_subset, half_search))

    print(f"Processing {len(tasks)} grid points across {n_workers} workers...")

    with mp.Pool(processes=n_workers) as pool:
        results = pool.map(_process_single_point, tasks)

    u = np.zeros((len(ys), len(xs)), dtype=np.float64)
    v = np.zeros((len(ys), len(xs)), dtype=np.float64)
    scores = np.zeros((len(ys), len(xs)), dtype=np.float64)

    for idx, (dx, dy, score) in enumerate(results):
        i = idx // len(xs)
        j = idx % len(xs)
        u[i, j] = dx
        v[i, j] = dy
        scores[i, j] = score

    return xs, ys, u, v, scores