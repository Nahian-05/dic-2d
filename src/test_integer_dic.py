"""
Test integer-pixel DIC on synthetic rigid translations.

Loads a speckle image, shifts it by known amounts, and checks
whether the ZNCC search recovers the correct displacement.
"""

import numpy as np
import cv2
import os
import matplotlib.pyplot as plt

from dic_core import extract_subset, zncc, search_integer_displacement


def translate_image(image, dx, dy):
    """Shift an image by (dx, dy) pixels using OpenCV warpAffine."""
    rows, cols = image.shape
    M = np.float32([[1, 0, dx],
                     [0, 1, dy]])
    shifted = cv2.warpAffine(image, M, (cols, rows),
                              borderMode=cv2.BORDER_REFLECT)
    return shifted


def main():
    # load the medium-density speckle image
    img_path = os.path.join(os.path.dirname(__file__), "..",
                            "images", "synthetic", "speckle_medium.png")
    ref_image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

    if ref_image is None:
        print(f"Could not load image at {img_path}")
        return

    print(f"Loaded reference image: {ref_image.shape}")

    # test displacements
    test_shifts = [(5, 0), (10, 0), (20, 0), (0, 7), (8, 12)]

    # pick a subset centre safely away from edges
    cx, cy = 256, 256
    half_subset = 15
    half_search = 25

    results = []

    for true_dx, true_dy in test_shifts:
        # create deformed image by shifting
        def_image = translate_image(ref_image, true_dx, true_dy)

        # run DIC
        found_dx, found_dy, score = search_integer_displacement(
            ref_image, def_image, cx, cy,
            half_subset=half_subset, half_search=half_search
        )

        error = np.sqrt((found_dx - true_dx)**2 + (found_dy - true_dy)**2)
        results.append((true_dx, true_dy, found_dx, found_dy, score, error))

        print(f"True: ({true_dx:+3d}, {true_dy:+3d})  "
              f"Found: ({found_dx:+3d}, {found_dy:+3d})  "
              f"ZNCC: {score:.6f}  Error: {error:.2f} px")

    # plot recovered vs true displacement
    true_magnitudes = [np.sqrt(r[0]**2 + r[1]**2) for r in results]
    found_magnitudes = [np.sqrt(r[2]**2 + r[3]**2) for r in results]

    plt.figure(figsize=(8, 6))
    plt.plot(true_magnitudes, found_magnitudes, 'bo-', markersize=8, label='Recovered')
    plt.plot([0, 25], [0, 25], 'r--', label='Perfect recovery')
    plt.xlabel('True displacement (pixels)')
    plt.ylabel('Recovered displacement (pixels)')
    plt.title('Integer-Pixel DIC Validation')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plot_path = os.path.join(os.path.dirname(__file__), "..",
                             "images", "dic_validation.png")
    plt.savefig(plot_path, dpi=150)
    plt.show()
    print(f"\nValidation plot saved to {plot_path}")


if __name__ == "__main__":
    main()