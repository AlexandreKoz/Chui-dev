"""Compiled kernels shared by the N-body control and the hybrid.

Field convention (identical to the frozen prototype): unit periodic box,
total mass 1, lap(phi) = rho - 1, PCS assignment, exact-gradient gather.
Differences from the frozen kernels are implementation only and apply to
BOTH arms: the grid is padded by three periodic layers so that a 4x4 stencil
needs no per-index modulo, and kick, drift and deposit of a particle are
fused in one pass.  Equality with the frozen kernels to round-off is tested.
All loops are serial with a fixed summation order (deterministic).
"""
from __future__ import annotations

from math import comb

import numba
import numpy as np

PAD = 3
_FM = {"contract", "nsz"}      # fused multiply-add allowed; no reassociation

# Compact prefilter for the quintic B-spline, written in s = second central difference:
#   c = (1 - s/4 + 13/240 s^2 + G3 s^3 + G4 s^4 + G5 s^5) z .
# The first three terms are the exact inverse series (reproduces quintic polynomials); G3..G5 are a
# minimax fit.  At every wavenumber: defect symbol <= 1.18 (e + 3e-8), e = rms interpolation-error symbol
# of the cardinal quintic spline.  (For very well resolved modes, where both are below 1e-7, the plain
# ratio rises to 4.3; tests/test_carrier.py.)
FIR_SERIES = (1.0, -0.25, 13.0 / 240.0, -0.0116311, 0.00148058, -0.00140444)
FIR_W = 5


def fir_taps():
    """Symmetric taps g[0..10] of the prefilter (half width 5)."""
    d2 = np.array([1.0, -2.0, 1.0])
    out = np.zeros(2 * FIR_W + 1)
    pw = np.array([1.0])
    for c in FIR_SERIES:
        h = (len(pw) - 1) // 2
        out[FIR_W - h:FIR_W + h + 1] += c * pw
        pw = np.convolve(pw, d2)
    return out


def bspline5_weights(t):
    """The six quintic B-spline weights at offsets t in [0, 1): value = sum_a w[a] c[i0 - 2 + a]."""
    t = np.asarray(t, dtype=float)

    def beta(x):
        return sum((-1) ** k * comb(6, k) * np.maximum(x + 3 - k, 0.0) ** 5 for k in range(7)) / 120.0
    return np.stack([beta(t + 2 - a) for a in range(6)])


@numba.njit(cache=True, fastmath=_FM, inline="always")
def _w4(t, w):
    s = 1.0 - t
    w[0] = s * s * s / 6.0
    w[1] = (4.0 + t * t * (3.0 * t - 6.0)) / 6.0
    w[2] = (4.0 + s * s * (3.0 * s - 6.0)) / 6.0
    w[3] = t * t * t / 6.0


@numba.njit(cache=True, fastmath=_FM, inline="always")
def _d4(t, d):
    s = 1.0 - t
    d[0] = -0.5 * s * s
    d[1] = 0.5 * t * (3.0 * t - 4.0)
    d[2] = -0.5 * s * (3.0 * s - 4.0)
    d[3] = 0.5 * t * t


@numba.njit(cache=True)
def pad_field(phi, out):
    ng = phi.shape[0]
    for i in range(ng + PAD):
        ii = i if i < ng else i - ng
        for j in range(ng):
            out[i, j] = phi[ii, j]
        for j in range(PAD):
            out[i, ng + j] = phi[ii, j]


@numba.njit(cache=True)
def fold_density(rp, out):
    """Fold the padded accumulation grid into out (ng, ng) and scale by ng^2."""
    ng = out.shape[0]
    s = float(ng * ng)
    for i in range(ng):
        for j in range(ng):
            out[i, j] = rp[i, j]
    for i in range(ng):
        for j in range(PAD):
            out[i, j] += rp[i, ng + j]
    for i in range(PAD):
        for j in range(ng):
            out[i, j] += rp[ng + i, j]
        for j in range(PAD):
            out[i, j] += rp[ng + i, ng + j]
    for i in range(ng):
        for j in range(ng):
            out[i, j] *= s


@numba.njit(cache=True, fastmath=_FM)
def push_particles(phi, rho, z, kappa, dt, mass):
    """Fused in-place step of particles z[M, 4] = (x, y, px, py):
    p += -kappa grad V(x);  x += dt p;  deposit mass at the new x."""
    ng = phi.shape[0] - PAD
    msk = ng - 1
    kn = kappa * ng
    wa = np.empty(4); wb = np.empty(4); da = np.empty(4); db = np.empty(4)
    for m in range(z.shape[0]):
        u = z[m, 0] * ng; v = z[m, 1] * ng
        fu = np.floor(u); fv = np.floor(v)
        _w4(u - fu, wa); _w4(v - fv, wb); _d4(u - fu, da); _d4(v - fv, db)
        i0 = (int(fu) - 1) & msk; j0 = (int(fv) - 1) & msk
        g0 = 0.0; g1 = 0.0
        for a in range(4):
            r0 = 0.0; r1 = 0.0
            for b in range(4):
                f = phi[i0 + a, j0 + b]
                r0 += wb[b] * f
                r1 += db[b] * f
            g0 += da[a] * r0
            g1 += wa[a] * r1
        px = z[m, 2] - kn * g0
        py = z[m, 3] - kn * g1
        x = z[m, 0] + dt * px
        y = z[m, 1] + dt * py
        z[m, 0] = x; z[m, 1] = y; z[m, 2] = px; z[m, 3] = py
        u = x * ng; v = y * ng
        fu = np.floor(u); fv = np.floor(v)
        _w4(u - fu, wa); _w4(v - fv, wb)
        i0 = (int(fu) - 1) & msk; j0 = (int(fv) - 1) & msk
        for a in range(4):
            wm = wa[a] * mass
            for b in range(4):
                rho[i0 + a, j0 + b] += wm * wb[b]


@numba.njit(cache=True, fastmath=_FM)
def kick_particles(phi, z, kappa):
    ng = phi.shape[0] - PAD
    msk = ng - 1
    kn = kappa * ng
    wa = np.empty(4); wb = np.empty(4); da = np.empty(4); db = np.empty(4)
    for m in range(z.shape[0]):
        u = z[m, 0] * ng; v = z[m, 1] * ng
        fu = np.floor(u); fv = np.floor(v)
        _w4(u - fu, wa); _w4(v - fv, wb); _d4(u - fu, da); _d4(v - fv, db)
        i0 = (int(fu) - 1) & msk; j0 = (int(fv) - 1) & msk
        g0 = 0.0; g1 = 0.0
        for a in range(4):
            r0 = 0.0; r1 = 0.0
            for b in range(4):
                f = phi[i0 + a, j0 + b]
                r0 += wb[b] * f
                r1 += db[b] * f
            g0 += da[a] * r0
            g1 += wa[a] * r1
        z[m, 2] -= kn * g0
        z[m, 3] -= kn * g1


@numba.njit(cache=True, fastmath=_FM)
def deposit_particles(rho, z, mass):
    ng = rho.shape[0] - PAD
    msk = ng - 1
    wa = np.empty(4); wb = np.empty(4)
    for m in range(z.shape[0]):
        u = z[m, 0] * ng; v = z[m, 1] * ng
        fu = np.floor(u); fv = np.floor(v)
        _w4(u - fu, wa); _w4(v - fv, wb)
        i0 = (int(fu) - 1) & msk; j0 = (int(fv) - 1) & msk
        for a in range(4):
            wm = wa[a] * mass
            for b in range(4):
                rho[i0 + a, j0 + b] += wm * wb[b]


# ---------------------------------------------------------------------------
# sheet tiles: nodal state D[slot, 4, B, B] = (d1, d2, p1, p2), x = xi + d
# ---------------------------------------------------------------------------
@numba.njit(cache=True, fastmath=_FM)
def push_nodes(phi, D, tI, tJ, h, offs, kappa, dt):
    """Kick (field at the current position) and drift of all nodes/tracers of the live tiles.
    Label of entry (r, c) of tile (I, J): ((I B + offs[r]) h, (J B + offs[c]) h)."""
    ng = phi.shape[0] - PAD
    msk = ng - 1
    kn = kappa * ng
    n1 = D.shape[2]; n2 = D.shape[3]
    wa = np.empty(4); wb = np.empty(4); da = np.empty(4); db = np.empty(4)
    for q in range(D.shape[0]):
        for r in range(n1):
            q1 = tI[q] * h * 8.0 + offs[r] * h
            for c in range(n2):
                q2 = tJ[q] * h * 8.0 + offs[c] * h
                u = (q1 + D[q, 0, r, c]) * ng
                v = (q2 + D[q, 1, r, c]) * ng
                fu = np.floor(u); fv = np.floor(v)
                _w4(u - fu, wa); _w4(v - fv, wb); _d4(u - fu, da); _d4(v - fv, db)
                i0 = (int(fu) - 1) & msk; j0 = (int(fv) - 1) & msk
                g0 = 0.0; g1 = 0.0
                for a in range(4):
                    r0 = 0.0; r1 = 0.0
                    for b in range(4):
                        f = phi[i0 + a, j0 + b]
                        r0 += wb[b] * f
                        r1 += db[b] * f
                    g0 += da[a] * r0
                    g1 += wa[a] * r1
                px = D[q, 2, r, c] - kn * g0
                py = D[q, 3, r, c] - kn * g1
                D[q, 2, r, c] = px
                D[q, 3, r, c] = py
                D[q, 0, r, c] += dt * px
                D[q, 1, r, c] += dt * py


@numba.njit(cache=True, fastmath=_FM)
def tile_coefficients(D, nb9, taps, comp, win, tmp, C):
    """B-spline coefficients of component `comp` on the 13 x 13 window (-2..10) of one tile, from
    the nodal data of the tile and its eight neighbours (slots nb9[3, 3])."""
    for a in range(23):                           # nodal index a - 7 in -7..15
        ia = a + 1
        ta = ia >> 3; ra = ia & 7
        for tb in range(3):
            s = nb9[ta, tb]
            lo = 1 if tb == 0 else 0
            for rb in range(lo, 8):
                win[a, tb * 8 + rb - 1] = D[s, comp, ra, rb]
    for r in range(13):
        for c in range(23):
            tmp[r, c] = taps[5] * win[r + 5, c]
        for m in range(1, 6):
            g = taps[5 + m]
            for c in range(23):
                tmp[r, c] += g * (win[r + 5 - m, c] + win[r + 5 + m, c])
    for r in range(13):
        for c in range(13):
            C[r, c] = taps[5] * tmp[r, c + 5]
        for m in range(1, 6):
            g = taps[5 + m]
            for c in range(13):
                C[r, c] += g * (tmp[r, c + 5 - m] + tmp[r, c + 5 + m])


@numba.njit(cache=True, fastmath=_FM)
def tile_evaluate(C, W, T, V):
    """V[r, c] = sum W[r%sub] x W[c%sub] C on the (8 sub)^2 lattice of one tile.  W[sub, 6]."""
    sub = W.shape[0]
    for cell in range(8):
        for m in range(sub):
            r = cell * sub + m
            for c in range(13):
                T[c] = W[m, 0] * C[cell, c]
            for a in range(1, 6):
                w = W[m, a]
                for c in range(13):
                    T[c] += w * C[cell + a, c]
            for k in range(sub):
                w0 = W[k, 0]; w1 = W[k, 1]; w2 = W[k, 2]; w3 = W[k, 3]; w4 = W[k, 4]; w5 = W[k, 5]
                for cc in range(8):
                    V[r, cc * sub + k] = (w0 * T[cc] + w1 * T[cc + 1] + w2 * T[cc + 2] + w3 * T[cc + 3]
                                          + w4 * T[cc + 4] + w5 * T[cc + 5])


@numba.njit(cache=True, fastmath=_FM)
def deposit_tiles(rho, D, nbr, aI, aJ, h, taps, W, us, mass):
    """Evaluate the carrier on the sample lattice of every active tile and deposit it.
    us[8 sub]: sample abscissae in cell units.  Equal mass per sample."""
    ng = rho.shape[0] - PAD
    msk = ng - 1
    nq = us.shape[0]
    win = np.empty((23, 23)); tmp = np.empty((13, 23)); C = np.empty((13, 13)); T = np.empty(13)
    X = np.empty((nq, nq)); Y = np.empty((nq, nq))
    wa = np.empty(4); wb = np.empty(4)
    for q in range(nbr.shape[0]):
        tile_coefficients(D, nbr[q], taps, 0, win, tmp, C)
        tile_evaluate(C, W, T, X)
        tile_coefficients(D, nbr[q], taps, 1, win, tmp, C)
        tile_evaluate(C, W, T, Y)
        for r in range(nq):
            q1 = (aI[q] * 8.0 + us[r]) * h
            for c in range(nq):
                u = (q1 + X[r, c]) * ng
                v = ((aJ[q] * 8.0 + us[c]) * h + Y[r, c]) * ng
                fu = np.floor(u); fv = np.floor(v)
                _w4(u - fu, wa); _w4(v - fv, wb)
                i0 = (int(fu) - 1) & msk; j0 = (int(fv) - 1) & msk
                for a in range(4):
                    wm = wa[a] * mass
                    for b in range(4):
                        rho[i0 + a, j0 + b] += wm * wb[b]


@numba.njit(cache=True, fastmath=_FM)
def sample_tiles(D, nbr, aI, aJ, h, taps, W, us, out):
    """Phase-space samples (x, y, px, py) of the listed tiles: out[nt, nq*nq, 4] (row-major labels)."""
    nq = us.shape[0]
    win = np.empty((23, 23)); tmp = np.empty((13, 23)); C = np.empty((13, 13)); T = np.empty(13)
    V = np.empty((nq, nq))
    for q in range(nbr.shape[0]):
        for comp in range(4):
            tile_coefficients(D, nbr[q], taps, comp, win, tmp, C)
            tile_evaluate(C, W, T, V)
            for r in range(nq):
                q1 = (aI[q] * 8.0 + us[r]) * h
                for c in range(nq):
                    s = V[r, c]
                    if comp == 0:
                        s = q1 + s
                    elif comp == 1:
                        s = (aJ[q] * 8.0 + us[c]) * h + s
                    out[q, r * nq + c, comp] = s


@numba.njit(cache=True, fastmath=_FM)
def gather_points(phi, x, a):
    """a[M, 2] = -grad V at x[M, >=2]."""
    ng = phi.shape[0] - PAD
    msk = ng - 1
    wa = np.empty(4); wb = np.empty(4); da = np.empty(4); db = np.empty(4)
    for m in range(x.shape[0]):
        u = x[m, 0] * ng; v = x[m, 1] * ng
        fu = np.floor(u); fv = np.floor(v)
        _w4(u - fu, wa); _w4(v - fv, wb); _d4(u - fu, da); _d4(v - fv, db)
        i0 = (int(fu) - 1) & msk; j0 = (int(fv) - 1) & msk
        g0 = 0.0; g1 = 0.0
        for ia in range(4):
            for b in range(4):
                f = phi[i0 + ia, j0 + b]
                g0 += da[ia] * wb[b] * f
                g1 += wa[ia] * db[b] * f
        a[m, 0] = -g0 * ng
        a[m, 1] = -g1 * ng


class Field:
    """PM field: buffers, Poisson solve (same continuous Green function as the frozen PMGrid)."""

    def __init__(self, ng):
        if ng & (ng - 1):
            raise ValueError("ng must be a power of two")
        self.ng = ng
        k = 2.0 * np.pi * np.fft.fftfreq(ng, d=1.0 / ng)
        kr = 2.0 * np.pi * np.fft.rfftfreq(ng, d=1.0 / ng)
        k2 = k[:, None] ** 2 + kr[None, :] ** 2
        k2[0, 0] = 1.0
        self.green = -1.0 / k2
        self.green[0, 0] = 0.0
        self.rho_pad = np.zeros((ng + PAD, ng + PAD))
        self.phi_pad = np.zeros((ng + PAD, ng + PAD))
        self.rho = np.zeros((ng, ng))
        self.n_solves = 0

    def begin(self):
        self.rho_pad[:] = 0.0

    def finish(self):
        fold_density(self.rho_pad, self.rho)
        self.solve()

    def solve(self):
        s = np.fft.rfft2(self.rho)
        s *= self.green
        pad_field(np.fft.irfft2(s, s=self.rho.shape), self.phi_pad)
        self.n_solves += 1

    @property
    def phi(self):
        return self.phi_pad[:self.ng, :self.ng]

    def potential_energy(self):
        return 0.5 * float(np.mean((self.rho - self.rho.mean()) * self.phi))
