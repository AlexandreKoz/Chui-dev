"""OFFLINE scoring against same-PM references, and stream counting.  Never imported by src/maker."""
from __future__ import annotations

import os

import numba
import numpy as np

import common
from maker import frozen  # noqa: F401
from shadapt.diagnostics import compare_fields
from shadapt.kernels import PMGrid


def scoring_index(n_side):
    """(offset o, sample indices i, column j) such that label (i + 1/2)/n_side = (16 j + o)/4096."""
    i = np.arange(n_side)
    num = (2 * i + 1) * 4096
    ok = num % (2 * n_side) == 0
    m = num // (2 * n_side)
    for o in (1, 2, 4, 8):
        sel = i[ok & (m % 16 == o)]
        if len(sel) == 256:
            return o, sel, m[sel] // 16
    raise ValueError(f"no scoring labels on the {n_side} lattice (supported: 256, 512, 768, 1024, 1536, 2048)")


def label_subset(run):
    """(256, 256, 4) states at the scoring labels (small, chunked: does not disturb the RSS peak)."""
    n = run.n_side if hasattr(run, "n_side") else run.n
    o, sel, _ = scoring_index(n)
    run.sync()
    if hasattr(run, "z"):
        idx = (sel[:, None] * n + sel[None, :]).ravel()
        return o, run.z[idx].reshape(256, 256, 4).copy()
    pos = np.full(n, -1)
    pos[sel] = np.arange(256)
    out = np.full((256, 256, 4), np.nan)
    for I0, J0, nq, st in run.label_state():
        for q in range(len(I0)):
            r, c = pos[I0[q]:I0[q] + nq], pos[J0[q]:J0[q] + nq]
            a, b = np.nonzero(r >= 0)[0], np.nonzero(c >= 0)[0]
            if len(a) and len(b):
                out[np.ix_(r[a], c[b])] = st[q].reshape(nq, nq, 4)[np.ix_(a, b)]
    return o, out


@numba.njit(cache=True)
def _deposit_weighted(rho, u, v, w):
    """PCS deposit of weights w at (u, v) in cell units on a periodic (n1, n2) grid."""
    n1, n2 = rho.shape
    wa = np.empty(4); wb = np.empty(4)
    for m in range(len(u)):
        fu = np.floor(u[m]); fv = np.floor(v[m])
        for t, k in ((u[m] - fu, wa), (v[m] - fv, wb)):
            s = 1.0 - t
            k[0] = s ** 3 / 6; k[1] = (4 + t * t * (3 * t - 6)) / 6; k[2] = (4 + s * s * (3 * s - 6)) / 6; k[3] = t ** 3 / 6
        for a in range(4):
            for b in range(4):
                rho[(int(fu) - 1 + a) % n1, (int(fv) - 1 + b) % n2] += w[m] * wa[a] * wb[b]


PMAX = 1.5          # momentum half range of the (x, px) marginal


def moments(run):
    """Label-free distribution observables of ALL samples (offline):
      j1, j2     momentum density on the PM grid;   s   trace of the momentum flux, sum m p^2, on the PM grid;
      f          mollified marginal distribution f(x, px) on a 128 x 128 (x, px) grid (PCS mollifier)."""
    run.sync()
    ng = run.f.ng
    g = dict(j1=np.zeros((ng, ng)), j2=np.zeros((ng, ng)), s=np.zeros((ng, ng)), f=np.zeros((128, 128)))
    if hasattr(run, "z"):
        parts = (run.z[a:a + 65536] for a in range(0, len(run.z), 65536))
    else:
        parts = (st.reshape(-1, 4) for _, _, _, st in run.label_state())
    for z in parts:
        u, v = z[:, 0] * ng, z[:, 1] * ng
        if np.abs(z[:, 2]).max(initial=0.0) > 0.98 * PMAX:
            raise ValueError("momentum range of the marginal exceeded")
        _deposit_weighted(g["j1"], u, v, z[:, 2] * run.mass * ng ** 2)
        _deposit_weighted(g["j2"], u, v, z[:, 3] * run.mass * ng ** 2)
        _deposit_weighted(g["s"], u, v, (z[:, 2] ** 2 + z[:, 3] ** 2) * run.mass * ng ** 2)
        _deposit_weighted(g["f"], z[:, 0] * 128, (z[:, 2] + PMAX) / (2 * PMAX) * 128, np.full(len(z), run.mass * 128 ** 2))
    return g


class Reference:
    def __init__(self, ic, ng, n=None, dt=0.01):
        for nn in ([n] if n else [4096, 2048]):
            p = os.path.join(common.DATA, f"ref_{ic}_ng{ng}_n{nn}" + ("" if dt == 0.01 else f"_dt{dt}") + ".npz")
            if os.path.exists(p):
                self.z = np.load(p)
                self.name, self.n, self.ng = os.path.basename(p), nn, ng
                return
        raise FileNotFoundError(f"reference {ic} PM {ng}: run exp01_reference.py")

    def score(self, t, sub, rho, mom=None, pm=None):
        o, st = sub
        ref = self.z[f"z_{t}_{o}"]
        e = st - ref
        out = dict(x_rms=float(np.sqrt(np.mean(np.sum(e[..., :2] ** 2, -1)))), x_max=float(np.abs(e[..., :2]).max()),
                   p_rms=float(np.sqrt(np.mean(np.sum(e[..., 2:] ** 2, -1)))), p_max=float(np.abs(e[..., 2:]).max()))
        out.update(compare_fields(pm or PMGrid(self.ng), rho, self.z[f"rho_{t}"]))
        if mom is not None:
            for k, v in mom.items():
                r = self.z[f"{k}_{t}"]
                out[f"{k}_rel"] = float(np.sqrt(np.mean((v - r) ** 2) / np.mean((r - (r.mean() if k == "f" else 0.0)) ** 2)))
        return out


@numba.njit(cache=True)
def stream_count(x, ng):
    """Number of label triangles covering each PM cell centre; x[n, n, 2] unwrapped positions of a regular
    label lattice (label period 1).  1 = single stream; 3, 5, ... = multistream."""
    n = x.shape[0]
    cnt = np.zeros((ng, ng), dtype=np.int32)
    P = np.empty((4, 2))
    for i in range(n):
        for j in range(n):
            for k in range(4):
                a = i + (k >> 1)
                b = j + (k & 1)
                P[k, 0] = (x[a % n, b % n, 0] + (1.0 if a == n else 0.0)) * ng - 0.5
                P[k, 1] = (x[a % n, b % n, 1] + (1.0 if b == n else 0.0)) * ng - 0.5
            for t in range(2):
                if t == 0:
                    ax, ay, bx, by, cx, cy = P[0, 0], P[0, 1], P[2, 0], P[2, 1], P[1, 0], P[1, 1]
                else:
                    ax, ay, bx, by, cx, cy = P[3, 0], P[3, 1], P[1, 0], P[1, 1], P[2, 0], P[2, 1]
                det = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
                if det == 0.0:
                    continue
                for u in range(int(np.ceil(min(ax, bx, cx))), int(np.floor(max(ax, bx, cx))) + 1):
                    for v in range(int(np.ceil(min(ay, by, cy))), int(np.floor(max(ay, by, cy))) + 1):
                        s = ((u - ax) * (cy - ay) - (v - ay) * (cx - ax)) / det
                        r = ((bx - ax) * (v - ay) - (by - ay) * (u - ax)) / det
                        if s >= 0 and r >= 0 and s + r < 1:
                            cnt[u % ng, v % ng] += 1
    return cnt


def stream_stats(run):
    """Two different diagnostics.  fold: fraction of LABEL area with reversed orientation (triangles of the sample
    lattice).  multistream: fraction of MASS (and of volume) in PM cells covered by more than one sheet."""
    run.sync()
    n = run.n_side if hasattr(run, "n_side") else run.n
    x = run.lattice()[..., :2] if hasattr(run, "lattice") else run.z[:, :2].reshape(n, n, 2)
    ng = run.f.ng
    c = stream_count(np.ascontiguousarray(x), ng)
    d1, d2 = np.roll(x, -1, 0) - x, np.roll(x, -1, 1) - x
    d1[-1, :, 0] += 1.0
    d2[:, -1, 1] += 1.0
    det = d1[..., 0] * d2[..., 1] - d1[..., 1] * d2[..., 0]
    rho = run.f.rho
    return dict(fold_label_fraction=float((det <= 0).mean()), multistream_mass=float(rho[c > 1].sum() / rho.sum()),
                multistream_volume=float((c > 1).mean()), max_streams=int(c.max()))
