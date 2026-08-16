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
def compute_steepest_descent(interp, cx, cy, half_size, p):
    """
    Compute the steepest descent images for the first-order shape function.

    For each pixel (dx, dy) in the subset, computes the 6-element gradient
    of the warped intensity g(x', y') with respect to the shape function
    parameters p = (u, ux, uy, v, vx, vy).

    Parameters
    ----------
    interp : RectBivariateSpline
        Bicubic interpolator for the deformed image.
    cx, cy : float
        Reference subset centre.
    half_size : int
        Half the subset side length.
    p : np.ndarray
        Current shape function estimate.

    Returns
    -------
    sd : np.ndarray
        Steepest descent array of shape (N_pixels, 6), where each row
        contains (dg/du, dg/dux, dg/duy, dg/dv, dg/dvx, dg/dvy).
    dx_flat, dy_flat : np.ndarray
        Flattened local offsets from the subset centre (for reuse).
    """
    offsets = np.arange(-half_size, half_size + 1)
    dx_grid, dy_grid = np.meshgrid(offsets, offsets)

    # warped coordinates under current shape function estimate
    x_w, y_w = warp_coordinates(cx, cy, half_size, p)

    # image gradients at warped locations
    gx = interp(y_w, x_w, dx=1, grid=False)  # note: scipy dx=1 -> derivative in first arg = y
    gy = interp(y_w, x_w, dy=1, grid=False)  # scipy dy=1 -> derivative in second arg = x

    # scipy convention: interp(y, x), so dx=1 means d/dy, dy=1 means d/dx
    # rename for clarity: g_x is spatial gradient in image-x direction
    g_x_img = gy  # derivative w.r.t. x (second argument to interp)
    g_y_img = gx  # derivative w.r.t. y (first argument to interp)

    # steepest descent images: 6 components per pixel
    # dg/du = g_x,  dg/dux = g_x * dx,  dg/duy = g_x * dy
    # dg/dv = g_y,  dg/dvx = g_y * dx,  dg/dvy = g_y * dy
    sd_u  = g_x_img
    sd_ux = g_x_img * dx_grid
    sd_uy = g_x_img * dy_grid
    sd_v  = g_y_img
    sd_vx = g_y_img * dx_grid
    sd_vy = g_y_img * dy_grid

    # stack into (N_pixels, 6) matrix
    sd = np.stack([sd_u.ravel(), sd_ux.ravel(), sd_uy.ravel(),
                    sd_v.ravel(), sd_vx.ravel(), sd_vy.ravel()], axis=1)

    return sd, dx_grid.ravel(), dy_grid.ravel()


def refine_subpixel_nr(ref_image, interp, cx, cy, p0, half_size,
                        max_iter=30, tol=1e-4):
    """
    Refine a subset displacement to sub-pixel accuracy using Newton-Raphson.

    Iteratively optimises the ZNSSD correlation criterion over a first-order
    shape function using the Gauss-Newton approximated Hessian (Vendroux &
    Knauss 1998).

    Parameters
    ----------
    ref_image : np.ndarray
        Reference image (used to extract the fixed reference subset).
    interp : RectBivariateSpline
        Bicubic interpolator built from the deformed image.
    cx, cy : int
        Reference subset centre.
    p0 : np.ndarray
        Initial guess (6-element vector), typically from integer-pixel search.
    half_size : int
        Half the subset side length.
    max_iter : int
        Maximum NR iterations before giving up.
    tol : float
        Convergence tolerance on the L2 norm of parameter update.

    Returns
    -------
    p : np.ndarray
        Refined 6-element shape function vector.
    zncc_score : float
        Final ZNCC score after refinement.
    n_iter : int
        Number of iterations taken.
    converged : bool
        True if convergence tolerance was met before max_iter.
    """
    # extract reference subset (fixed throughout iteration)
    f = extract_subset(ref_image, cx, cy, half_size)
    f_mean = f.mean()
    f_centred = f - f_mean
    f_norm = np.sqrt(np.sum(f_centred ** 2))

    if f_norm == 0:
        # flat reference subset — can't correlate
        return p0.copy(), 0.0, 0, False

    f_normalised = f_centred / f_norm

    p = p0.astype(np.float64).copy()

    for iteration in range(max_iter):
        # sample deformed image under current shape function
        g = sample_subset_subpixel(interp, cx, cy, half_size, *p)
        g_mean = g.mean()
        g_centred = g - g_mean
        g_norm = np.sqrt(np.sum(g_centred ** 2))

        if g_norm == 0:
            return p, 0.0, iteration, False

        g_normalised = g_centred / g_norm

        # residual (per-pixel intensity difference in the ZNSSD criterion)
        residual = f_normalised - g_normalised  # shape (subset, subset)

        # steepest descent images at current p
        sd, _, _ = compute_steepest_descent(interp, cx, cy, half_size, p)
        # sd has shape (N_pixels, 6)

        # normalise steepest descent by g_norm (chain rule through the ZNSSD)
        sd_normalised = sd / g_norm

        # gradient of correlation criterion: -2 * sum(residual * sd)
        # flatten residual to match sd's first dimension
        residual_flat = residual.ravel()
        gradient = -sd_normalised.T @ residual_flat  # shape (6,)

        # Gauss-Newton Hessian approximation: H ~= sd^T @ sd
        hessian = sd_normalised.T @ sd_normalised  # shape (6, 6)

        # solve H * dp = -gradient  =>  dp = -H^-1 * gradient
        try:
            dp = np.linalg.solve(hessian, -gradient)
        except np.linalg.LinAlgError:
            # singular Hessian, iteration failed
            return p, 0.0, iteration, False

        # update
        p = p + dp

        # convergence check on parameter update norm
        if np.linalg.norm(dp) < tol:
            # compute final ZNCC for reporting
            g_final = sample_subset_subpixel(interp, cx, cy, half_size, *p)
            zncc_score = zncc(f, g_final)
            return p, zncc_score, iteration + 1, True

    # did not converge within max_iter
    g_final = sample_subset_subpixel(interp, cx, cy, half_size, *p)
    zncc_score = zncc(f, g_final)
    return p, zncc_score, max_iter, False
def compute_displacement_field_subpixel(ref_image, def_image,
                                           half_subset=15, half_search=15,
                                           grid_step=10, margin=None,
                                           max_iter=30, tol=1e-4):
    """
    Compute the full-field sub-pixel displacement between two images.

    For each grid point: (1) integer-pixel ZNCC search, then
    (2) Newton-Raphson refinement to sub-pixel accuracy.

    Parameters
    ----------
    ref_image, def_image : np.ndarray
        Reference and deformed greyscale images.
    half_subset : int
        Half the correlation subset size (default 15 -> 31x31 subset).
    half_search : int
        Half the integer search window (default 15).
    grid_step : int
        Spacing between grid points in pixels (default 10).
    margin : int or None
        Border margin. If None, uses half_subset + half_search.
    max_iter : int
        Maximum NR iterations per grid point.
    tol : float
        NR convergence tolerance on parameter update norm.

    Returns
    -------
    xs, ys : np.ndarray
        1D arrays of grid coordinates.
    u, v : np.ndarray
        2D arrays of sub-pixel x- and y-displacements.
    scores : np.ndarray
        2D array of final ZNCC scores.
    converged : np.ndarray
        2D boolean array marking which grid points converged.
    """
    H, W = ref_image.shape

    if margin is None:
        margin = half_subset + half_search

    xs = np.arange(margin, W - margin, grid_step)
    ys = np.arange(margin, H - margin, grid_step)

    u = np.zeros((len(ys), len(xs)), dtype=np.float64)
    v = np.zeros((len(ys), len(xs)), dtype=np.float64)
    scores = np.zeros((len(ys), len(xs)), dtype=np.float64)
    converged = np.zeros((len(ys), len(xs)), dtype=bool)

    # build interpolator ONCE (expensive), reuse for every grid point
    interp = build_interpolator(def_image)

    for i, cy in enumerate(ys):
        for j, cx in enumerate(xs):
            # stage 1: integer-pixel search
            dx_int, dy_int, _ = search_integer_displacement(
                ref_image, def_image, cx, cy,
                half_subset=half_subset, half_search=half_search
            )

            # stage 2: NR sub-pixel refinement
            p0 = initial_guess_from_integer(dx_int, dy_int)
            p_refined, score, _, conv = refine_subpixel_nr(
                ref_image, interp, cx, cy, p0, half_subset,
                max_iter=max_iter, tol=tol
            )

            u[i, j] = p_refined[0]
            v[i, j] = p_refined[3]
            scores[i, j] = score
            converged[i, j] = conv

        print(f"row {i+1}/{len(ys)} done")

    return xs, ys, u, v, scores, converged


def _process_single_point_subpixel(args):
    """
    Worker function for parallel sub-pixel field processing.
    Module-level for multiprocessing.
    """
    (ref_image, def_image, cx, cy, half_subset, half_search,
      max_iter, tol) = args

    # integer stage
    dx_int, dy_int, _ = search_integer_displacement(
        ref_image, def_image, cx, cy,
        half_subset=half_subset, half_search=half_search
    )

    # NR stage — build interp inside worker (each worker builds its own)
    interp = build_interpolator(def_image)
    p0 = initial_guess_from_integer(dx_int, dy_int)
    p_refined, score, _, conv = refine_subpixel_nr(
        ref_image, interp, cx, cy, p0, half_subset,
        max_iter=max_iter, tol=tol
    )

    return p_refined[0], p_refined[3], score, conv


def compute_displacement_field_subpixel_parallel(ref_image, def_image,
                                                    half_subset=15, half_search=15,
                                                    grid_step=10, margin=None,
                                                    max_iter=30, tol=1e-4,
                                                    n_workers=None):
    """
    Parallel version of compute_displacement_field_subpixel.

    Note: builds interpolator inside each worker (small overhead per call).
    For a shared interpolator would need mp.shared_memory, deferred to Week 5.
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
            tasks.append((ref_image, def_image, cx, cy,
                          half_subset, half_search, max_iter, tol))

    print(f"Processing {len(tasks)} grid points across {n_workers} workers...")

    with mp.Pool(processes=n_workers) as pool:
        results = pool.map(_process_single_point_subpixel, tasks)

    u = np.zeros((len(ys), len(xs)), dtype=np.float64)
    v = np.zeros((len(ys), len(xs)), dtype=np.float64)
    scores = np.zeros((len(ys), len(xs)), dtype=np.float64)
    converged = np.zeros((len(ys), len(xs)), dtype=bool)

    for idx, (u_val, v_val, score, conv) in enumerate(results):
        i = idx // len(xs)
        j = idx % len(xs)
        u[i, j] = u_val
        v[i, j] = v_val
        scores[i, j] = score
        converged[i, j] = conv

    return xs, ys, u, v, scores, converged
def compute_strain_naive(xs, ys, u, v):
    """
    Compute strain fields by naive central-difference differentiation of the
    displacement field.

    This is the baseline method. It does not include any smoothing — noise in
    the displacement field is amplified directly into the strain field.
    Use compute_strain_lsq for the recommended (smoothing-included) approach.

    Parameters
    ----------
    xs, ys : np.ndarray
        1D arrays of grid coordinates (pixel positions of the displacement
        field grid points).
    u, v : np.ndarray
        2D displacement fields, shape (len(ys), len(xs)).

    Returns
    -------
    exx : np.ndarray
        du/dx normal strain, same shape as u.
    eyy : np.ndarray
        dv/dy normal strain, same shape as u.
    exy : np.ndarray
        0.5 * (du/dy + dv/dx) tensor shear strain, same shape as u.
    """
    # grid spacings in pixels
    # xs and ys should be evenly spaced, so we can take a single dx / dy
    dx = xs[1] - xs[0]
    dy = ys[1] - ys[0]

    # np.gradient uses central differences in the interior and forward/backward
    # differences at the boundaries. Returns derivative in each axis direction.
    # For a 2D array indexed [i, j] with i -> y, j -> x, we get (du_dy, du_dx).
    du_dy, du_dx = np.gradient(u, dy, dx)
    dv_dy, dv_dx = np.gradient(v, dy, dx)

    exx = du_dx
    eyy = dv_dy
    exy = 0.5 * (du_dy + dv_dx)

    return exx, eyy, exy
def compute_strain_lsq(xs, ys, u, v, window_half=2):
    """
    Compute strain fields by pointwise local least-squares plane fitting.

    At each grid point, fits a plane through the displacement values in a
    (2*window_half+1) x (2*window_half+1) local window and extracts strain
    components from the plane's slopes. This is the Pan-recommended approach
    for DIC strain estimation — combines smoothing and differentiation
    optimally.

    Parameters
    ----------
    xs, ys : np.ndarray
        1D arrays of grid coordinates.
    u, v : np.ndarray
        2D displacement fields.
    window_half : int
        Half-width of the local fitting window in grid points (default 2 -> 5x5
        window of 25 grid points). Larger windows smooth more but blur real
        strain gradients.

    Returns
    -------
    exx, eyy, exy : np.ndarray
        Strain components, same shape as u.
    """
    ny, nx = u.shape

    # grid spacings in pixels
    dx_px = xs[1] - xs[0]
    dy_px = ys[1] - ys[0]

    # preallocate outputs
    exx = np.zeros_like(u)
    eyy = np.zeros_like(u)
    exy = np.zeros_like(u)

    # local window offsets in grid units
    offsets = np.arange(-window_half, window_half + 1)
    dj_grid, di_grid = np.meshgrid(offsets, offsets)  # shape (win, win)
    # convert grid offsets to pixel offsets
    dx_win = dj_grid.ravel() * dx_px  # 1D array, length win^2
    dy_win = di_grid.ravel() * dy_px

    # build the design matrix for the plane fit: [1, dx, dy] per point
    # this is the same for every grid point, so build it once
    n_points = dx_win.size
    A = np.column_stack([np.ones(n_points), dx_win, dy_win])  # shape (n_points, 3)

    # normal equations pieces (also same for every grid point)
    # for the fit z = A @ [a0, a1, a2], the LSQ solution is
    # [a0, a1, a2] = (A^T A)^-1 A^T z
    AtA_inv_At = np.linalg.pinv(A)  # shape (3, n_points), applies to any RHS

    # loop over grid points
    for i in range(ny):
        for j in range(nx):
            # figure out which window points are inside the grid
            i_lo = max(0, i - window_half)
            i_hi = min(ny, i + window_half + 1)
            j_lo = max(0, j - window_half)
            j_hi = min(nx, j + window_half + 1)

            # extract the local displacement patches
            u_patch = u[i_lo:i_hi, j_lo:j_hi]
            v_patch = v[i_lo:i_hi, j_lo:j_hi]

            # if we hit a boundary, build a smaller design matrix on the fly
            if u_patch.shape != (2 * window_half + 1, 2 * window_half + 1):
                # boundary case: rebuild A for the reduced window
                loc_i = np.arange(i_lo - i, i_hi - i)
                loc_j = np.arange(j_lo - j, j_hi - j)
                dj_loc, di_loc = np.meshgrid(loc_j, loc_i)
                dx_loc = dj_loc.ravel() * dx_px
                dy_loc = di_loc.ravel() * dy_px
                A_loc = np.column_stack([np.ones(dx_loc.size), dx_loc, dy_loc])
                fit_u = np.linalg.lstsq(A_loc, u_patch.ravel(), rcond=None)[0]
                fit_v = np.linalg.lstsq(A_loc, v_patch.ravel(), rcond=None)[0]
            else:
                # full window: reuse precomputed pseudoinverse
                fit_u = AtA_inv_At @ u_patch.ravel()
                fit_v = AtA_inv_At @ v_patch.ravel()

            # fit_u = [a0, a1, a2] where a1 = du/dx, a2 = du/dy
            # fit_v = [b0, b1, b2] where b1 = dv/dx, b2 = dv/dy
            exx[i, j] = fit_u[1]
            eyy[i, j] = fit_v[2]
            exy[i, j] = 0.5 * (fit_u[2] + fit_v[1])

    return exx, eyy, exy