"""
Benchmark: serial vs parallel displacement field computation.
"""

import os
import time
import numpy as np
import cv2


def main():
    from dic_core import compute_displacement_field, compute_displacement_field_parallel

    ref = cv2.imread("images/synthetic/speckle_medium.png", cv2.IMREAD_GRAYSCALE)
    H, W = ref.shape

    # use the same 2-degree rotation as Task 2
    angle_deg = 2.0
    centre = (W / 2, H / 2)
    M = cv2.getRotationMatrix2D(centre, angle_deg, scale=1.0)
    deformed = cv2.warpAffine(ref, M, (W, H),
                               flags=cv2.INTER_CUBIC,
                               borderMode=cv2.BORDER_REFLECT)

    # serial run
    print("=" * 50)
    print("SERIAL run")
    print("=" * 50)
    t0 = time.perf_counter()
    xs_s, ys_s, u_s, v_s, scores_s = compute_displacement_field(
        ref, deformed,
        half_subset=15, half_search=15, grid_step=20
    )
    t_serial = time.perf_counter() - t0
    print(f"\nSerial time:   {t_serial:.2f} s")

    # parallel run
    print("\n" + "=" * 50)
    print("PARALLEL run")
    print("=" * 50)
    t0 = time.perf_counter()
    xs_p, ys_p, u_p, v_p, scores_p = compute_displacement_field_parallel(
        ref, deformed,
        half_subset=15, half_search=15, grid_step=20
    )
    t_parallel = time.perf_counter() - t0
    print(f"\nParallel time: {t_parallel:.2f} s")
    print(f"Speedup:       {t_serial / t_parallel:.2f}x")

    # correctness check: parallel result must match serial exactly
    print("\n" + "=" * 50)
    print("CORRECTNESS check")
    print("=" * 50)
    print(f"Max u difference:      {np.abs(u_s - u_p).max():.6f} px")
    print(f"Max v difference:      {np.abs(v_s - v_p).max():.6f} px")
    print(f"Max score difference:  {np.abs(scores_s - scores_p).max():.6f}")
    print("(all should be 0.000000 - parallel is bit-exact with serial)")


if __name__ == "__main__":
    main()