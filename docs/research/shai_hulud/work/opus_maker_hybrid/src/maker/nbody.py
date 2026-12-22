"""Lean N-body PM control: the competitor every hybrid statement is measured against.

One (M, 4) state array, one fused kick-drift-deposit pass per step (merged KDK kicks, one field
solve per step), initial data generated in chunks (no set-up peak)."""
from __future__ import annotations

import time

import numpy as np

from . import kernels as K


def lattice_state(ic, n, offset, rows=None, chunk_rows=64):
    """(x, y, px, py) of the label lattice ((i + offset)/n, (j + offset)/n), rows i in `rows`."""
    r0, r1 = rows or (0, n)
    out = np.empty(((r1 - r0) * n, 4))
    qj = (np.arange(n) + offset) / n
    for a in range(r0, r1, chunk_rows):
        b = min(r1, a + chunk_rows)
        qi = (np.arange(a, b) + offset) / n
        q = np.stack(np.meshgrid(qi, qj, indexing="ij"), axis=-1).reshape(-1, 2)
        x, p, _ = ic(q)
        s = slice((a - r0) * n, (b - r0) * n)
        out[s, 0:2] = x
        out[s, 2:4] = p
    return out


class LeanNBody:
    def __init__(self, ic, n, ng, offset=0.5):
        self.n, self.offset = int(n), float(offset)
        self.z = lattice_state(ic, n, offset)
        self.f = K.Field(ng)
        self.mass = 1.0 / float(n * n)
        self.t, self.step_count = 0.0, 0
        self._lag, self._dt = False, 0.0
        self.particle_steps = 0
        self.solve_field()

    def solve_field(self):
        self.f.begin()
        K.deposit_particles(self.f.rho_pad, self.z, self.mass)
        self.f.finish()

    def step(self, dt):
        if self._lag and self._dt != dt:
            self.sync()
        kappa = dt if self._lag else 0.5 * dt
        self.f.begin()
        K.push_particles(self.f.phi_pad, self.f.rho_pad, self.z, kappa, dt, self.mass)
        self.f.finish()
        self._lag, self._dt = True, dt
        self.t += dt
        self.step_count += 1
        self.particle_steps += len(self.z)

    def sync(self):
        """Apply the pending half kick; momenta are at time t afterwards."""
        if self._lag:
            K.kick_particles(self.f.phi_pad, self.z, 0.5 * self._dt)
            self._lag = False

    def integrals(self):
        self.sync()
        p = self.z[:, 2:4]
        Kin = 0.5 * self.mass * float(np.einsum("ij,ij->", p, p))
        P = self.mass * p.sum(axis=0)
        U = self.f.potential_energy()
        return dict(t=self.t, mass=self.mass * len(self.z), grid_mass=float(self.f.rho.mean()), Px=float(P[0]), Py=float(P[1]),
                    K=Kin, U=U, E=Kin + U)

    def state_bytes(self):
        return self.z.nbytes

    def labels(self):
        """Integer label numerators m such that label = m / (2 n) (offset 1/2) along one dimension."""
        return 2 * np.arange(self.n) + int(round(2 * self.offset))
