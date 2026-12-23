"""Computable constants of the discrete stability theorem (research/maker_hybrid_math.md, Theorem 3).
Diagnostics only: no solver or policy uses them."""
import numba
import numpy as np

# sup |grad (B2 x B3)| <= sqrt((1 * 2/3)^2 + (3/4 * 2/3)^2) = 0.8334 (cell units)
KERNEL_LIP = 0.84


@numba.njit(cache=True)
def mixed_density(z, r23, r32):
    """Deposits with the kernels B2 x B3 and B3 x B2 centred on the staggered points (derivative kernels of PCS)."""
    ng = r23.shape[0]
    w3 = np.empty((2, 4)); w2 = np.empty((2, 3)); i3 = np.empty(2, np.int64); i2 = np.empty(2, np.int64)
    for m in range(z.shape[0]):
        for d in range(2):
            u = z[m, d] * ng
            f = np.floor(u); t = u - f; s = 1 - t
            i3[d] = int(f) - 1
            w3[d, 0] = s ** 3 / 6; w3[d, 1] = (4 + t * t * (3 * t - 6)) / 6; w3[d, 2] = (4 + s * s * (3 * s - 6)) / 6; w3[d, 3] = t ** 3 / 6
            # quadratic B-spline centred on half-integer points j + 1/2, j = f - 1, f, f + 1
            i2[d] = int(f) - 1
            w2[d, 0] = 0.5 * s * s; w2[d, 1] = 0.5 + t * s; w2[d, 2] = 0.5 * t * t
        for a in range(3):
            for b in range(4):
                r23[(i2[0] + a) % ng, (i3[1] + b) % ng] += w2[0, a] * w3[1, b]
                r32[(i3[0] + b) % ng, (i2[1] + a) % ng] += w3[0, b] * w2[1, a]


def hessian_hull(phi):
    """Upper bound of |Hess V|_op everywhere: second derivatives of a cubic B-spline series are convex
    combinations of the second differences of its coefficients."""
    ng = phi.shape[0]
    d11 = np.roll(phi, -1, 0) - 2 * phi + np.roll(phi, 1, 0)
    d22 = np.roll(phi, -1, 1) - 2 * phi + np.roll(phi, 1, 1)
    d1 = np.roll(phi, -1, 0) - phi
    d12 = np.roll(d1, -1, 1) - d1
    return ng ** 2 * (max(np.abs(d11).max(), np.abs(d22).max()) + np.abs(d12).max())
