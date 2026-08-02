"""
Core DIC engine — integer-pixel ZNCC matching.

Implements Zero-mean Normalized Cross-Correlation (ZNCC) for
finding subset displacements between reference and deformed images.
"""

import numpy as np
from scipy.interpolate import RectBivariateSpline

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
def build_interpolator(image):
    """
    Build a bicubic spline interpolator for an image.

    Wraps scipy's RectBivariateSpline to provide continuous access
    to image intensity at any (possibly non-integer) coordinate,
    plus its spatial gradients.

    Parameters
    ----------
    image : np.ndarray
        Greyscale image (2D array).

    Returns
    -------
    interp : RectBivariateSpline
        Callable interpolator. Usage:
          interp(y, x)              -> intensity at (x, y)
          interp(y, x, dy=1)        -> gradient in y-direction at (x, y)
          interp(y, x, dx=1)        -> gradient in x-direction at (x, y)

    Notes
    -----
    Note the (y, x) argument order — scipy uses (row, column) convention.
    kx=ky=3 selects bicubic (degree 3) spline in both directions.
    """
    H, W = image.shape
    y_coords = np.arange(H)
    x_coords = np.arange(W)
    return RectBivariateSpline(y_coords, x_coords,
                                image.astype(np.float64),
                                kx=3, ky=3)


def sample_subset_subpixel(interp, cx, cy, half_size,
                             u=0.0, ux=0.0, uy=0.0,
                             v=0.0, vx=0.0, vy=0.0):
    """
    Sample a subset from an interpolated image using a first-order shape function.

    For each pixel offset (dx, dy) within the subset, computes the
    warped location in the deformed image according to:
        x' = cx + dx + u + ux*dx + uy*dy
        y' = cy + dy + v + vx*dx + vy*dy

    and samples the interpolator at that location.

    Parameters
    ----------
    interp : RectBivariateSpline
        Bicubic interpolator built via build_interpolator.
    cx, cy : float
        Reference subset centre.
    half_size : int
        Half the subset side length.
    u, v : float
        Translation components of the shape function.
    ux, uy, vx, vy : float
        Displacement gradients (first-order shape function).

    Returns
    -------
    subset : np.ndarray
        (2*half_size+1) x (2*half_size+1) array of interpolated intensities.
    """
    # local offsets within the subset, from -half_size to +half_size
    offsets = np.arange(-half_size, half_size + 1)
    dx_grid, dy_grid = np.meshgrid(offsets, offsets)

    # warped coordinates in the deformed image (first-order shape function)
    x_warped = cx + dx_grid + u + ux * dx_grid + uy * dy_grid
    y_warped = cy + dy_grid + v + vx * dx_grid + vy * dy_grid

    # sample the interpolator at every warped location
    # grid=False tells scipy to treat inputs as coordinate pairs, not a mesh
    return interp(y_warped, x_warped, grid=False)
def warp_coordinates(cx, cy, half_size, p):
    """
    Apply a first-order shape function to a subset grid.

    Given a subset centred at (cx, cy) in the reference image and a
    6-parameter shape function vector p, returns the warped coordinates
    for every pixel in the subset.

    Parameters
    ----------
    cx, cy : float
        Reference subset centre coordinates.
    half_size : int
        Half the subset side length.
    p : np.ndarray or tuple
        Shape function parameters (u, ux, uy, v, vx, vy).

    Returns
    -------
    x_warped, y_warped : np.ndarray
        (2*half_size+1) x (2*half_size+1) arrays of warped coordinates
        in the deformed image.
    """
    u, ux, uy, v, vx, vy = p

    offsets = np.arange(-half_size, half_size + 1)
    dx_grid, dy_grid = np.meshgrid(offsets, offsets)

    x_warped = cx + dx_grid + u + ux * dx_grid + uy * dy_grid
    y_warped = cy + dy_grid + v + vx * dx_grid + vy * dy_grid

    return x_warped, y_warped


def zncc_subpixel(f, g_warped):
    """
    Compute ZNCC between the reference subset and a warped deformed subset.

    Identical to zncc() but named separately for clarity in the
    sub-pixel context. The reference subset f is fixed; g_warped is
    obtained by sampling the interpolator at warped coordinates.

    Parameters
    ----------
    f : np.ndarray
        Reference subset (float64).
    g_warped : np.ndarray
        Warped deformed subset from sample_subset_subpixel (float64).

    Returns
    -------
    score : float
        ZNCC coefficient in [-1, 1].
    """
    return zncc(f, g_warped)


def initial_guess_from_integer(dx_int, dy_int):
    """
    Convert integer-pixel displacement to a first-order shape function vector.

    Newton-Raphson needs a 6-element initial guess. Given the integer
    displacement from Week 3's solver, we assume zero displacement gradients
    (no local stretch, rotation, or shear) as a starting point.

    Parameters
    ----------
    dx_int, dy_int : int
        Integer-pixel displacements from search_integer_displacement.

    Returns
    -------
    p0 : np.ndarray
        6-element shape function vector: (u, ux, uy, v, vx, vy).
    """
    return np.array([dx_int, 0.0, 0.0, dy_int, 0.0, 0.0], dtype=np.float64)