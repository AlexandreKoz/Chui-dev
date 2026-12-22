"""State-only retain / refine / release policies.  No reference, no file access, no scoring data.

Signals (per active tile, all in PM cells):
  defect     max over the tile's sentinels of |sentinel - carrier| at time t;
  predicted  the same for the second-order look-ahead  x + tau p + tau^2/2 a(x): the displacement error a
             release at time t + tau would commit, including the momentum error it inherits;
  tau_c      smallest positive root of det(Dx + tau Dp) (finite differences of nodal data): time to caustic;
  ms         Eulerian multistream proximity: the tile meets, now or within `lead`, a PM cell that contains
             folded mass of ANY owner (sheet or released), dilated by `dil` cells.
"""
from __future__ import annotations

import numba
import numpy as np

from . import kernels as K
from .sheet_level import NODE_OFFS, SENT_CELLS, dilate, eval_matrix

_FM = {"contract", "nsz"}


@numba.njit(cache=True, fastmath=_FM)
def tile_points(D, nbr, taps, M1, M2, out):
    """Tensor evaluation out[nt, ncomp, m1, m2] = M1 C M2^T of every component of nodal data D."""
    win = np.empty((23, 23)); tmp = np.empty((13, 23)); C = np.empty((13, 13))
    m1 = M1.shape[0]; m2 = M2.shape[0]
    T = np.empty(13)
    for q in range(nbr.shape[0]):
        for comp in range(D.shape[1]):
            K.tile_coefficients(D, nbr[q], taps, comp, win, tmp, C)
            for r in range(m1):
                for c in range(13):
                    s = 0.0
                    for a in range(13):
                        s += M1[r, a] * C[a, c]
                    T[c] = s
                for k in range(m2):
                    s = 0.0
                    for c in range(13):
                        s += T[c] * M2[k, c]
                    out[q, comp, r, k] = s


@numba.njit(cache=True)
def tile_strain(D, nbr, h, detmin, tauc, fold, fx):
    """Finite-difference strain on the 64 cells of every tile.  detmin, tauc [nt]; fold[nt, 64] flags of
    folded cells; fx[nt, 64, 4] = displacement and momentum at the cell centre."""
    nt = nbr.shape[0]
    a = np.empty((4, 9, 9))
    for q in range(nt):
        for comp in range(4):
            for r in range(9):
                for c in range(9):
                    s = nbr[q, 1 + (r >> 3), 1 + (c >> 3)]
                    a[comp, r, c] = D[s, comp, r & 7, c & 7]
        dm = np.inf
        tm = np.inf
        g = 0.5 / h
        for r in range(8):
            for c in range(8):
                e = np.empty((4, 2))
                for comp in range(4):
                    v00 = a[comp, r, c]; v10 = a[comp, r + 1, c]; v01 = a[comp, r, c + 1]; v11 = a[comp, r + 1, c + 1]
                    e[comp, 0] = g * (v10 + v11 - v00 - v01)
                    e[comp, 1] = g * (v01 + v11 - v00 - v10)
                    fx[q, r * 8 + c, comp] = 0.25 * (v00 + v10 + v01 + v11)
                x11 = 1.0 + e[0, 0]; x12 = e[0, 1]; x21 = e[1, 0]; x22 = 1.0 + e[1, 1]
                p11 = e[2, 0]; p12 = e[2, 1]; p21 = e[3, 0]; p22 = e[3, 1]
                c0 = x11 * x22 - x12 * x21
                c1 = x11 * p22 + p11 * x22 - x12 * p21 - p12 * x21
                c2 = p11 * p22 - p12 * p21
                fold[q, r * 8 + c] = c0 <= 0.0
                if c0 < dm:
                    dm = c0
                t = np.inf
                if c0 <= 0.0:
                    t = 0.0
                elif abs(c2) < 1e-14 * (abs(c1) + 1e-300):
                    if c1 < 0.0:
                        t = -c0 / c1
                else:
                    dd = c1 * c1 - 4.0 * c2 * c0
                    if dd >= 0.0:
                        # numerically stable pair of roots
                        s = -0.5 * (c1 + (np.sqrt(dd) if c1 >= 0 else -np.sqrt(dd)))
                        for rt in (s / c2, c0 / s if s != 0.0 else np.inf):
                            if rt > 0.0 and rt < t:
                                t = rt
                if t < tm:
                    tm = t
        detmin[q] = dm
        tauc[q] = tm


@numba.njit(cache=True)
def swarm_fold_cells(z, nt, nq, ng, mask):
    """Mark the PM cells of released mass that is folded.  The orientation is read on the node-cell scale
    (stride nq/8), i.e. at the same label resolution as the strain of the retained tiles."""
    st = nq // 8
    for q in range(nt):
        o = q * nq * nq
        for r in range(0, nq - st, st):
            for c in range(0, nq - st, st):
                m = o + r * nq + c
                k = m + st * nq
                ax = z[k, 0] - z[m, 0]; ay = z[k, 1] - z[m, 1]
                bx = z[m + st, 0] - z[m, 0]; by = z[m + st, 1] - z[m, 1]
                if ax * by - ay * bx <= 0.0:
                    mask[int(np.floor(z[m, 0] * ng)) % ng, int(np.floor(z[m, 1] * ng)) % ng] = True


@numba.njit(cache=True)
def _mark_folds(fold, fx, ng, mask):
    for q in range(fold.shape[0]):
        for k in range(64):
            if fold[q, k]:
                mask[int(np.floor(fx[q, k, 0] * ng)) % ng, int(np.floor(fx[q, k, 1] * ng)) % ng] = True


@numba.njit(cache=True)
def _dilate_cells(mask):
    ng = mask.shape[0]
    out = np.zeros_like(mask)
    for i in range(ng):
        for j in range(ng):
            if mask[i, j]:
                for a in (-1, 0, 1):
                    for b in (-1, 0, 1):
                        out[(i + a) % ng, (j + b) % ng] = True
    return out


@numba.njit(cache=True)
def _touches(fx, ng, mask, lead, hit):
    for q in range(fx.shape[0]):
        for k in range(64):
            for w in range(3):
                tt = 0.5 * w * lead
                i = int(np.floor((fx[q, k, 0] + tt * fx[q, k, 2]) * ng)) % ng
                j = int(np.floor((fx[q, k, 1] + tt * fx[q, k, 3]) * ng)) % ng
                if mask[i, j]:
                    hit[q] = True
                    break
            if hit[q]:
                break


def predicted_defect(run, level, tau, now=False):
    """Sentinel defect [PM cells] of every active tile of a level at look-ahead tau (and, for diagnostics,
    at tau = 0 if `now`).  Look-ahead: one drift with the half-kicked momentum, x + tau (p + tau a / 2)."""
    s, ng = run.levels[level], run.f.ng
    M = eval_matrix(SENT_CELLS)
    out = np.empty((s.n_active, 2, 2, 2))
    res = []
    for tt in ((0.0, tau) if now else (tau,)):
        D, E = s.D.copy(), s.E.copy()
        K.push_nodes(run.f.phi_pad, D, s.tI, s.tJ, s.h, NODE_OFFS, 0.5 * tt, tt)
        K.push_nodes(run.f.phi_pad, E, s.aI, s.aJ, s.h, SENT_CELLS, 0.5 * tt, tt)
        tile_points(D[:, :2], s.nbr, s.taps, M, M, out)
        res.append(np.sqrt(((E[:, :2] - out) ** 2).sum(axis=1)).max(axis=(1, 2)) * ng)
    return res if now else res[0]


def strain(run, level):
    s = run.levels[level]
    n = s.n_active
    dm, tc, fo, fx = np.empty(n), np.empty(n), np.empty((n, 64), dtype=np.bool_), np.empty((n, 64, 4))
    tile_strain(s.D, s.nbr, s.h, dm, tc, fo, fx)
    c = np.arange(8) + 0.5
    fx[:, :, 0] += np.repeat((s.aI[:, None] * 8.0 + c[None, :]) * s.h, 8, axis=1)
    fx[:, :, 1] += np.tile((s.aJ[:, None] * 8.0 + c[None, :]) * s.h, (1, 8))
    return dm, tc, fo, fx


def multistream_proximity(run, strains, lead, dil):
    """Boolean flag per active tile of every level (list), and the masked cell fraction."""
    ng = run.f.ng
    mask = np.zeros((ng, ng), dtype=np.bool_)
    for (_, _, fo, fx) in strains:
        _mark_folds(fo, fx, ng, mask)
    for w in run.swarms:
        swarm_fold_cells(w.z, len(w.I), w.nq, ng, mask)
    for _ in range(dil):
        mask = _dilate_cells(mask)
    out = []
    for (_, _, _, fx) in strains:
        hit = np.zeros(len(fx), dtype=np.bool_)
        _touches(fx, ng, mask, lead, hit)
        out.append(hit)
    return out, float(mask.mean())


# Frozen on the "stress" calibration case at PM 128 before any run of the held-out case
# (reports/EXPERIMENT_PLAN.md).
FROZEN = dict(tau=0.2, interval=5, ms_lead=0.3, ms_dil=2, seed=0.3, refine=False)


def frozen_causal(ng, n_side, tol_factor=1.0, **override):
    """The frozen causal policy.  Tolerance [PM cells] = 2.56e-3 r^-4, r = n_side / ng samples per cell: the
    order at which the sampling (alias) error of the PCS deposit falls, so that the admitted carrier defect
    keeps a fixed proportion to the error the sample lattice commits anyway."""
    return Causal(tol=tol_factor * 2.56e-3 * (ng / n_side) ** 4, **{**FROZEN, **override})


class FixedTime:
    """Controlled switch (NOT the proposed algorithm): release everything, or a given mask, at time t."""

    def __init__(self, t_release, tiles=None):
        self.t_release, self.tiles, self.done = float(t_release), tiles, False

    def due(self, run):
        return not self.done and run.t >= self.t_release - 1e-9

    def act(self, run):
        for l, s in enumerate(run.levels):
            if s.n_active:
                run.release(np.argwhere(s.active) if self.tiles is None else self.tiles, "fixed_time", l)
        self.done = True

    def state(self):
        return dict(kind="fixed", done=self.done)

    def restore(self, st):
        self.done = st["done"]


class Causal:
    """Prospective local decision law.

    Every `interval` steps, for every active tile: predicted defect eta over the look-ahead tau.
      eta <= tol                                   retain (cheapest action)
      eta >  tol, refinement admissible            refine (level < max, eta <= tol * gain, ring available)
      otherwise                                    release
    `gain` = 2^3: the smallest order the PM force regularity leaves after one time integration.
    Options: `ms_lead` > 0 adds multistream proximity and `seed` > 0 the pre-caustic seed tau_c <= seed as
    release conditions.  `ring` releases the 8 neighbours of a triggered tile (spatial hysteresis).
    Release is one-way and a refined tile can only be released or refined again, so a label never
    returns to a cheaper state: temporal oscillation is impossible by construction.
    Budget: if a request does not fit, tiles are taken in order of decreasing eta (ties: tile index)."""

    def __init__(self, tol=1e-5, tau=0.2, interval=5, gain=8.0, refine=False, ms_lead=0.0, ms_dil=2, seed=0.0, ring=False, use_defect=True):
        self.p = dict(tol=tol, tau=tau, interval=interval, gain=gain, refine=refine, ms_lead=ms_lead, ms_dil=ms_dil, seed=seed, ring=ring,
                      use_defect=use_defect)
        self.history = []

    def due(self, run):
        return run.step_count % self.p["interval"] == 0 and any(s.n_active for s in run.levels)

    def act(self, run):
        p = self.p
        rec = dict(step=run.step_count, t=run.t)
        flags, etas = [], []
        need_strain = p["ms_lead"] > 0 or p["seed"] > 0
        strains = [strain(run, l) for l in range(len(run.levels))] if need_strain else None
        prox = [np.zeros(s.n_active, dtype=bool) for s in run.levels]
        if p["ms_lead"] > 0:
            prox, rec["ms_cells"] = multistream_proximity(run, strains, p["ms_lead"], p["ms_dil"])
        for l, s in enumerate(run.levels):
            eta = predicted_defect(run, l, p["tau"]) if s.n_active and p["use_defect"] else np.zeros(s.n_active)
            f = (eta > p["tol"]) if p["use_defect"] else np.zeros(s.n_active, dtype=bool)
            if need_strain and p["seed"] > 0:
                prox[l] = prox[l] | (strains[l][1] <= p["seed"])
            etas.append(eta)
            flags.append((f, prox[l]))
            rec[f"L{l}"] = dict(active=s.n_active, eta=float(eta.max(initial=0.0)), over=int(f.sum()), prox=int(prox[l].sum()))
        for l in range(len(run.levels)):
            s = run.levels[l]
            f, px = flags[l]
            trig = f | px
            if len(trig) != s.n_active or not trig.any():      # (level 1 may have grown by refinements of level 0 in this call)
                continue
            can = p["refine"] and l + 1 < len(run.levels)
            ref = trig & ~px & (etas[l] <= p["tol"] * p["gain"]) if can else np.zeros_like(trig)
            rel = trig & ~ref
            want = np.zeros((s.nb, s.nb), dtype=bool)
            want[s.aI[rel], s.aJ[rel]] = True
            if p["ring"]:
                want = dilate(want) & s.active
            if ref.any():
                m = np.zeros_like(want)
                m[s.aI[ref], s.aJ[ref]] = True
                _, bad = run.refine(np.argwhere(m & ~want), "defect", l, dict(eta=float(etas[l][ref].max())))
                if len(bad):
                    want[bad[:, 0], bad[:, 1]] = True
                s = run.levels[l]
            if want.any():
                info = dict(eta=float(etas[l].max()), n_defect=int(f.sum()), n_prox=int(px.sum()))
                r = run.release(np.argwhere(want), "defect" if f.any() else "proximity", l, info)
                if r["status"] == "denied_budget":
                    self._fit(run, l, want, etas[l], flags[l], info)
        rec["released"] = run.released_fraction()
        self.history.append(rec)

    def _fit(self, run, l, want, eta, _flags, info):
        """Largest prefix of the request (by decreasing eta, then tile index) that fits the budget."""
        s = run.levels[l]
        full = np.zeros((s.nb, s.nb))
        full[s.aI, s.aJ] = eta
        ids = np.argwhere(want & s.active)
        ids = ids[np.lexsort((ids[:, 1], ids[:, 0], -full[ids[:, 0], ids[:, 1]]))]
        room = run.byte_budget - run.state_bytes() - s.D.nbytes - s.E.nbytes
        k = max(0, int(room // (s.nq ** 2 * 32)))
        if k:
            run.release(ids[:k], "defect_partial_budget", l, info)

    def state(self):
        return dict(kind="causal", params=self.p, history=self.history)

    def restore(self, st):
        self.p, self.history = st["params"], st["history"]
