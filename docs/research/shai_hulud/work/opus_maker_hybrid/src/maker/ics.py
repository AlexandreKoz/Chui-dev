"""Initial conditions: exactly Lagrangian growing modes x0 = q + grad chi, p0 = grad chi.

"stress"  the frozen domain-wide three-mode collapse of Call 1 (calibration pattern);
"local"   two compact anisotropic, off-grid over-densities in a nearly uniform box
          (held-out pattern, localized collapse).
"""
from __future__ import annotations

import numpy as np

from . import frozen  # noqa: F401  (import path)
from shsheet.vp import GrowingModeIC


class LocalizedIC:
    """chi(q) = sum_b A_b g(q1-c1; k1) g(q2-c2; k2), g(u; k) = exp(k (cos 2 pi u - 1)): a periodic
    Gaussian of width s = 1/(2 pi sqrt k).  A_b is set so that the linear over-density
    -lap chi at the centre of blob b is `delta`."""

    periods = np.zeros(2)
    # centre, widths (box units), central linear over-density at t = 0
    BLOBS = (((0.4137, 0.5571), (0.075, 0.060), 0.34), ((0.8019, 0.1743), (0.045, 0.052), 0.26))

    def __init__(self, blobs=BLOBS):
        self.b = []
        for c, s, delta in blobs:
            k = [1.0 / (2.0 * np.pi * w) ** 2 for w in s]
            amp = delta / (4.0 * np.pi ** 2 * (k[0] + k[1]))
            self.b.append((c, k, amp))

    def __call__(self, q):
        t2 = 2.0 * np.pi
        chi = 0.0
        g0 = 0.0
        g1 = 0.0
        for c, k, amp in self.b:
            a, b = t2 * (q[..., 0] - c[0]), t2 * (q[..., 1] - c[1])
            v = amp * np.exp(k[0] * (np.cos(a) - 1.0) + k[1] * (np.cos(b) - 1.0))
            chi = chi + v
            g0 = g0 - t2 * k[0] * np.sin(a) * v
            g1 = g1 - t2 * k[1] * np.sin(b) * v
        g = np.stack([g0, g1], axis=-1)
        return q + g, g.copy(), chi + 0.5 * np.sum(g * g, axis=-1)


def make_ic(name):
    if name == "stress":
        return GrowingModeIC()
    if name == "local":
        return LocalizedIC()
    raise ValueError(name)
