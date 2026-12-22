"""Rank-2 tangent packets: a positive compression of k x k released samples (Phase C, research/alternative_release.md).

A packet is the push-forward of k x k equal masses at the label offsets u in {(a + 1/2)/k - 1/2}^2 under the affine
map  z = zbar + F u,  zbar in R^4, F in R^{4x2}.  Twelve doubles replace 4 k^2.  Its covariance F C F^T (C = E[u u^T]) is
positive semidefinite of rank <= 2 by construction.  Dynamics: centre as a particle, F by the tidal matrix at the centre.
Exact, also in discrete KDK time, if the force is affine over the packet."""
from __future__ import annotations

import numba
import numpy as np

from . import kernels as K
from .kernels import PAD, _FM, _d4, _w4


@numba.njit(cache=True, fastmath=_FM, inline="always")
def _dd4(t, e):
    e[0] = 1.0 - t
    e[1] = 3.0 * t - 2.0
    e[2] = 1.0 - 3.0 * t
    e[3] = t


@numba.njit(cache=True, fastmath=_FM)
def kick_packets(phi, c, F, kappa):
    """c[M, 4] = (x, y, px, py); F[M, 4, 2].  One gather of gradient and Hessian per packet."""
    ng = phi.shape[0] - PAD
    msk = ng - 1
    k1 = kappa * ng
    k2 = k1 * ng
    wa = np.empty(4); wb = np.empty(4); da = np.empty(4); db = np.empty(4); ea = np.empty(4); eb = np.empty(4)
    for m in range(c.shape[0]):
        u = c[m, 0] * ng; v = c[m, 1] * ng
        fu = np.floor(u); fv = np.floor(v)
        _w4(u - fu, wa); _w4(v - fv, wb); _d4(u - fu, da); _d4(v - fv, db); _dd4(u - fu, ea); _dd4(v - fv, eb)
        i0 = (int(fu) - 1) & msk; j0 = (int(fv) - 1) & msk
        g0 = 0.0; g1 = 0.0; h00 = 0.0; h01 = 0.0; h11 = 0.0
        for a in range(4):
            r0 = 0.0; r1 = 0.0; r2 = 0.0
            for b in range(4):
                f = phi[i0 + a, j0 + b]
                r0 += wb[b] * f; r1 += db[b] * f; r2 += eb[b] * f
            g0 += da[a] * r0; g1 += wa[a] * r1
            h00 += ea[a] * r0; h01 += da[a] * r1; h11 += wa[a] * r2
        c[m, 2] -= k1 * g0
        c[m, 3] -= k1 * g1
        for s in range(2):
            x = F[m, 0, s]; y = F[m, 1, s]
            F[m, 2, s] -= k2 * (h00 * x + h01 * y)
            F[m, 3, s] -= k2 * (h01 * x + h11 * y)


@numba.njit(cache=True, fastmath=_FM)
def drift_packets(c, F, dt):
    for m in range(c.shape[0]):
        c[m, 0] += dt * c[m, 2]; c[m, 1] += dt * c[m, 3]
        for s in range(2):
            F[m, 0, s] += dt * F[m, 2, s]
            F[m, 1, s] += dt * F[m, 3, s]


@numba.njit(cache=True, fastmath=_FM)
def deposit_packets(rho, c, F, k, mass):
    """k x k equal masses `mass` per packet: a positive quadrature of the affine image of the label cell."""
    ng = rho.shape[0] - PAD
    msk = ng - 1
    wa = np.empty(4); wb = np.empty(4)
    for m in range(c.shape[0]):
        for r in range(k):
            ur = (r + 0.5) / k - 0.5
            x0 = c[m, 0] + F[m, 0, 0] * ur; y0 = c[m, 1] + F[m, 1, 0] * ur
            for s in range(k):
                us = (s + 0.5) / k - 0.5
                u = (x0 + F[m, 0, 1] * us) * ng; v = (y0 + F[m, 1, 1] * us) * ng
                fu = np.floor(u); fv = np.floor(v)
                _w4(u - fu, wa); _w4(v - fv, wb)
                i0 = (int(fu) - 1) & msk; j0 = (int(fv) - 1) & msk
                for a in range(4):
                    wm = wa[a] * mass
                    for b in range(4):
                        rho[i0 + a, j0 + b] += wm * wb[b]


def offsets(k):
    u = (np.arange(k) + 0.5) / k - 0.5
    return np.stack(np.meshgrid(u, u, indexing="ij"), -1).reshape(-1, 2)


def compress(z):
    """Packets from sample blocks z[M, k, k, 4] of equal mass (positions in one periodic lift).
    Label least squares: exact mass, mean and label-first moment E[z u^T].  Returns (c, F, omega_x, omega_p):
    omega = rms distance of the samples to their images, the L2 cost of the label coupling (certificate)."""
    M, k = z.shape[:2]
    u = offsets(k)
    s = z.reshape(M, k * k, 4)
    c = s.mean(axis=1)
    var = float((u[:, 0] ** 2).mean())
    F = np.einsum("mqi,qj->mij", s, u) / (k * k * var)
    d = s - c[:, None] - np.einsum("mij,qj->mqi", F, u)
    return c, F, np.sqrt((d[..., :2] ** 2).sum(-1).mean(1)), np.sqrt((d[..., 2:] ** 2).sum(-1).mean(1))


def expand(c, F, k):
    """The k x k atoms of every packet: z[M, k, k, 4]."""
    return (c[:, None] + np.einsum("mij,qj->mqi", F, offsets(k))).reshape(len(c), k, k, 4)


class PacketRun:
    """Self-gravitating packets, optionally with Dirac atoms: same field, same merged-kick KDK as LeanNBody."""

    def __init__(self, ng, c, F, k, mass, z=None, t=0.0):
        self.c, self.F, self.k, self.mass, self.t = c, F, int(k), mass, t
        self.z = np.empty((0, 4)) if z is None else z
        self.f = K.Field(ng)
        self._lag, self._dt, self.step_count = False, 0.0, 0
        self.solve_field()

    def deposit(self):
        self.f.begin()
        deposit_packets(self.f.rho_pad, self.c, self.F, self.k, self.mass)
        if len(self.z):
            K.deposit_particles(self.f.rho_pad, self.z, self.mass)
        self.f.finish()

    solve_field = deposit

    def step(self, dt):
        kap = dt if self._lag else 0.5 * dt
        kick_packets(self.f.phi_pad, self.c, self.F, kap)
        drift_packets(self.c, self.F, dt)
        self.f.begin()
        if len(self.z):
            K.push_particles(self.f.phi_pad, self.f.rho_pad, self.z, kap, dt, self.mass)
        deposit_packets(self.f.rho_pad, self.c, self.F, self.k, self.mass)
        self.f.finish()
        self._lag, self._dt = True, dt
        self.t += dt
        self.step_count += 1

    def sync(self):
        if self._lag:
            kick_packets(self.f.phi_pad, self.c, self.F, 0.5 * self._dt)
            if len(self.z):
                K.kick_particles(self.f.phi_pad, self.z, 0.5 * self._dt)
            self._lag = False

    def nonlinearity(self):
        """State-only signal: |a(corner) - affine prediction| / (packet size scale), max over the four corners [acceleration]."""
        out = np.zeros(len(self.c))
        a0 = np.empty((len(self.c), 2))
        K.gather_points(self.f.phi_pad, self.c, a0)
        F1 = self.F.copy()
        F1[:, 2:] = 0.0
        kick_packets(self.f.phi_pad, self.c.copy(), F1, 1.0)     # F1[2:] = tidal matrix times F_x
        for u in ((-0.5, -0.5), (-0.5, 0.5), (0.5, -0.5), (0.5, 0.5)):
            u = np.array(u)
            a = np.empty_like(a0)
            K.gather_points(self.f.phi_pad, self.c + self.F @ u, a)
            out = np.maximum(out, np.linalg.norm(a - a0 - F1[:, 2:] @ u, axis=1))
        return out

    def state_bytes(self):
        return self.c.nbytes + self.F.nbytes + self.z.nbytes

    def integrals(self):
        self.sync()
        a = expand(self.c, self.F, self.k)[..., 2:].reshape(-1, 2)
        p = np.concatenate([a, self.z[:, 2:]])
        U = self.f.potential_energy()
        Kin = 0.5 * self.mass * float((p ** 2).sum())
        return dict(mass=self.mass * len(p), Px=float(self.mass * p[:, 0].sum()), Py=float(self.mass * p[:, 1].sum()), K=Kin, U=U, E=Kin + U)
