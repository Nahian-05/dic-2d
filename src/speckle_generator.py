"""
Synthetic speckle pattern generator for DIC testing.

Generates greyscale images with random Gaussian blob speckle patterns
at configurable density, blob size, and image dimensions.
"""

import numpy as np
import cv2
import os


def generate_speckle(width=512, height=512, n_speckles=2000,
                     min_radius=1.5, max_radius=3.5, seed=None):
    """
    Generate a synthetic speckle pattern image.

    Parameters
    ----------
    width : int
        Image width in pixels.
    height : int
        Image height in pixels.
    n_speckles : int
        Number of Gaussian blobs to place.
    min_radius : float
        Minimum blob radius (standard deviation of Gaussian) in pixels.
    max_radius : float
        Maximum blob radius in pixels.
    seed : int or None
        Random seed for reproducibility.

    Returns
    -------
    image : np.ndarray
        Greyscale uint8 image of shape (height, width).
    """
    rng = np.random.default_rng(seed)

    # start with a mid-grey background
    image = np.full((height, width), 128.0)

    # pixel coordinate grids
    y_coords = np.arange(height)
    x_coords = np.arange(width)

    for _ in range(n_speckles):
        # random blob centre
        cx = rng.uniform(0, width)
        cy = rng.uniform(0, height)

        # random radius and intensity (bright or dark blob)
        radius = rng.uniform(min_radius, max_radius)
        intensity = rng.choice([-1, 1]) * rng.uniform(80, 200)

        # only compute within a small window around the blob for speed
        margin = int(4 * radius)
        x_min = max(0, int(cx) - margin)
        x_max = min(width, int(cx) + margin + 1)
        y_min = max(0, int(cy) - margin)
        y_max = min(height, int(cy) + margin + 1)

        # local coordinate grids
        xs = x_coords[x_min:x_max]
        ys = y_coords[y_min:y_max]
        xx, yy = np.meshgrid(xs, ys)

        # 2D Gaussian blob
        gaussian = np.exp(-((xx - cx)**2 + (yy - cy)**2) / (2 * radius**2))
        image[y_min:y_max, x_min:x_max] += intensity * gaussian

    # normalise to 0-255 range
    image = image - image.min()
    if image.max() > 0:
        image = (image / image.max() * 255).astype(np.uint8)
    else:
        image = image.astype(np.uint8)

    return image


if __name__ == "__main__":
    output_dir = os.path.join(os.path.dirname(__file__), "..", "images", "synthetic")
    os.makedirs(output_dir, exist_ok=True)

    configs = [
        {"name": "sparse",  "n_speckles": 500,  "seed": 42},
        {"name": "medium",  "n_speckles": 2000, "seed": 42},
        {"name": "dense",   "n_speckles": 5000, "seed": 42},
    ]

    for cfg in configs:
        img = generate_speckle(n_speckles=cfg["n_speckles"], seed=cfg["seed"])
        filepath = os.path.join(output_dir, f"speckle_{cfg['name']}.png")
        cv2.imwrite(filepath, img)
        print(f"Saved {filepath}  ({cfg['n_speckles']} speckles, shape {img.shape})")