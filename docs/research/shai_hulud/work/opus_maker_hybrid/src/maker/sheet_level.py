"""One refinement level of the retained phase sheet: mass ownership and geometry ownership.

Label torus, n x n nodes, tiles of 8 x 8 nodes / cells.  Two DIFFERENT sets of tiles:

  active  the tiles whose label mass is owned by the sheet (they deposit);
  live    the tiles whose nodes are stored and evolved: active dilated by one ring.

A live tile that is not active is a ghost: geometry without mass.  The carrier of an active tile is
the quintic spline with the finite prefilter of kernels.FIR_SERIES; its stencil is contained in the
tile and its eight neighbours, so (Lemma L1) the represented sheet on a tile is a function of those
nine tiles only.  Every node is a massless characteristic of the common field and never reads the
carrier.  Consequently a tile outside `live` can be deleted without changing any deposited sample.

Each active tile also carries 2 x 2 `sentinels`: massless characteristics at the cell coordinates `sent`.  The
difference sentinel - carrier is the accumulated interpolation defect of the tile in the run's own
field, measured, not modelled, and without any reference solution.

Topology changes never mutate an instance: `rebuilt` returns a new one (see hybrid transactions)."""
from __future__ import annotations

import numpy as np

from . import kernels as K

B = 8
SENT_CELLS = np.array([1.5, 5.5])            # sentinel labels in cell units inside a tile (pre-registered policy)
# Midpoints are blind to the PM force ripple where the sheet is hardly deformed and h = Delta: it is odd about nodes and
# midpoints.  Off-symmetry phases see it (post hoc, used by the policy "v2").
SENT_CELLS_V2 = np.array([1.3, 5.7])
NODE_OFFS = np.arange(8.0)


def dilate(mask):
    """Periodic one-ring dilation of a tile mask."""
    m = mask | np.roll(mask, 1, 0) | np.roll(mask, -1, 0)
    return m | np.roll(m, 1, 1) | np.roll(m, -1, 1)


def eval_matrix(u):
    """(len(u), 13) matrix: values at cell coordinates u in [0, 8] from the coefficient window -2..10."""
    c = np.minimum(np.floor(u).astype(int), 7)
    w = K.bspline5_weights(np.asarray(u) - c)
    M = np.zeros((len(u), 13))
    for a in range(6):
        M[np.arange(len(u)), c + a] = w[a]
    return M


class SheetLevel:
    def __init__(self, n, sub, sent=SENT_CELLS):
        if n % B or n // B < 3 or (n & (n - 1)):
            raise ValueError("n must be a power of two with at least 3 tiles per dimension")
        self.n, self.nb, self.h, self.sub = int(n), int(n) // B, 1.0 / n, int(sub)
        self.nq = B * self.sub
        self.sent = np.asarray(sent, dtype=float)
        self.us = (np.arange(self.nq) + 0.5) / self.sub
        self.W = np.ascontiguousarray(K.bspline5_weights((np.arange(self.sub) + 0.5) / self.sub).T)
        self.taps = K.fir_taps()
        self._index(np.zeros((self.nb, self.nb), dtype=bool))
        self.D = np.empty((0, 4, B, B))
        self.E = np.empty((0, 4, 2, 2))

    # -- topology ---------------------------------------------------------------------------------
    def _index(self, active):
        self.active = active
        live = dilate(active)
        self.tI, self.tJ = (a.astype(np.int64) for a in np.nonzero(live))
        self.slot = np.full((self.nb, self.nb), -1, dtype=np.int32)
        self.slot[self.tI, self.tJ] = np.arange(len(self.tI), dtype=np.int32)
        self.aI, self.aJ = (a.astype(np.int64) for a in np.nonzero(active))
        r = np.array([-1, 0, 1])
        self.nbr = self.slot[(self.aI[:, None, None] + r[None, :, None]) % self.nb, (self.aJ[:, None, None] + r[None, None, :]) % self.nb]

    @property
    def n_active(self):
        return len(self.aI)

    @property
    def n_live(self):
        return len(self.tI)

    @classmethod
    def from_ic(cls, ic, n, sub, sent=SENT_CELLS):
        s = cls(n, sub, sent)
        s._index(np.ones((s.nb, s.nb), dtype=bool))
        s.D = s.evaluate_ic(ic, s.tI, s.tJ, NODE_OFFS)
        s.E = s.evaluate_ic(ic, s.aI, s.aJ, s.sent)
        return s

    def evaluate_ic(self, ic, I, J, offs, chunk=256):
        m = len(offs)
        out = np.empty((len(I), 4, m, m))
        for a in range(0, len(I), chunk):
            q1 = (I[a:a + chunk, None] * float(B) + offs[None, :]) * self.h
            q2 = (J[a:a + chunk, None] * float(B) + offs[None, :]) * self.h
            q = np.stack([np.broadcast_to(q1[:, :, None], (len(q1), m, m)), np.broadcast_to(q2[:, None, :], (len(q1), m, m))], axis=-1)
            x, p, _ = ic(q)
            out[a:a + chunk, 0:2] = np.moveaxis(x - q, -1, 1)
            out[a:a + chunk, 2:4] = np.moveaxis(p, -1, 1)
        return out

    def rebuilt(self, active, new_tiles=None):
        """New instance with ownership `active`.  Nodes of tiles that stay live are copied bit for bit.
        new_tiles = (I, J, D, E): nodal and sentinel data of tiles that must become live (refinement)."""
        s = object.__new__(SheetLevel)
        s.__dict__.update(n=self.n, nb=self.nb, h=self.h, sub=self.sub, nq=self.nq, us=self.us, W=self.W, taps=self.taps, sent=self.sent)
        s._index(active)
        src = self.slot[s.tI, s.tJ]
        s.D = np.empty((len(s.tI), 4, B, B))
        have = src >= 0
        s.D[have] = self.D[src[have]]
        old_a = np.full((self.nb, self.nb), -1, dtype=np.int64)
        old_a[self.aI, self.aJ] = np.arange(self.n_active)
        sa = old_a[s.aI, s.aJ]
        s.E = np.empty((len(s.aI), 4, 2, 2))
        s.E[sa >= 0] = self.E[sa[sa >= 0]]
        if new_tiles is not None:
            I, J, D, E = new_tiles
            pos = np.full((self.nb, self.nb), -1, dtype=np.int64)
            pos[I, J] = np.arange(len(I))
            m = ~have
            s.D[m] = D[pos[s.tI[m], s.tJ[m]]]
            have = have | (pos[s.tI, s.tJ] >= 0)
            m = sa < 0
            s.E[m] = E[pos[s.aI[m], s.aJ[m]]]
            sa = np.where(m, pos[s.aI, s.aJ], sa)
        if not have.all() or (sa < 0).any():
            raise RuntimeError("liveness violation: a required tile has no nodal data")
        return s

    # -- dynamics ---------------------------------------------------------------------------------
    def push(self, phi, kappa, dt):
        K.push_nodes(phi, self.D, self.tI, self.tJ, self.h, NODE_OFFS, kappa, dt)
        K.push_nodes(phi, self.E, self.aI, self.aJ, self.h, self.sent, kappa, dt)

    def deposit(self, rho, mass, sel=None):
        nbr, aI, aJ = (self.nbr, self.aI, self.aJ) if sel is None else (self.nbr[sel], self.aI[sel], self.aJ[sel])
        K.deposit_tiles(rho, self.D, nbr, aI, aJ, self.h, self.taps, self.W, self.us, mass)

    def sample(self, sel, us=None, D=None):
        """(x, y, px, py) at the tensor lattice `us` (cell units, equal phases in every cell) of the active tiles `sel`."""
        us = self.us if us is None else us
        sub = len(us) // B
        W = self.W if us is self.us else np.ascontiguousarray(K.bspline5_weights(us[:sub] - np.floor(us[:sub])).T)
        out = np.empty((len(sel), len(us) ** 2, 4))
        K.sample_tiles(self.D if D is None else D, self.nbr[sel], self.aI[sel], self.aJ[sel], self.h, self.taps, W, us, out)
        return out

    # -- accounting -------------------------------------------------------------------------------
    def nodes(self):
        """Evolving nodes: active, ghost, sentinels."""
        return self.n_active * B * B, (self.n_live - self.n_active) * B * B, self.n_active * 4

    def nbytes(self):
        return self.D.nbytes + self.E.nbytes + self.nbr.nbytes + self.slot.nbytes + self.active.nbytes + 2 * self.tI.nbytes + 2 * self.aI.nbytes
