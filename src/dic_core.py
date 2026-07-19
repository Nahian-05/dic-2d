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
    # step 1: subtract the mean
    f_tilde = f - f.mean()
    g_tilde = g - g.mean()

    # step 2: numerator — sum of element-wise products
    numerator = np.sum(f_tilde * g_tilde)

    # step 3: denominator — product of energies, square rooted
    denominator = np.sqrt(np.sum(f_tilde**2) * np.sum(g_tilde**2))

    # guard against flat patches (zero contrast)
    if denominator == 0:
        return 0.0

    return numerator / denominator


def search_integer_displacement(ref_image, def_image, cx, cy,
                                 half_subset=10, half_search=20):
    """
    Find the integer-pixel displacement of a subset between two images.

    Extracts a subset from the reference image at (cx, cy), then slides
    it across a search window in the deformed image, computing ZNCC at
    each candidate position. Returns the displacement with the highest score.

    Parameters
    ----------
    ref_image : np.ndarray
        Reference (undeformed) greyscale image.
    def_image : np.ndarray
        Deformed greyscale image.
    cx : int
        Subset centre x in the reference image.
    cy : int
        Subset centre y in the reference image.
    half_subset : int
        Half-size of the subset (default 10 → 21×21 subset).
    half_search : int
        Half-size of the search window (default 20 → searches ±20 pixels).

    Returns
    -------
    dx : int
        Displacement in x (columns).
    dy : int
        Displacement in y (rows).
    best_score : float
        ZNCC score at the best match position.
    """
    # extract reference subset
    f = extract_subset(ref_image, cx, cy, half_subset)

    best_score = -1.0
    dx, dy = 0, 0

    # scan over every candidate position in the search window
    for trial_dy in range(-half_search, half_search + 1):
        for trial_dx in range(-half_search, half_search + 1):
            # candidate centre in the deformed image
            gx = cx + trial_dx
            gy = cy + trial_dy

            # check bounds — make sure the full subset fits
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