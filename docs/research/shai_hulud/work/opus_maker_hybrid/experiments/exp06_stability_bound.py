"""Theorem 3 of research/maker_hybrid_math.md, evaluated along real runs.

Hybrid and N-body share the sample labels, so  E = ||hybrid - N-body||  in the label L2 norm is measured without any
reference.  The a-posteriori bound uses only the hybrid's own state: M (largest mixed-kernel density), Lambda (Hessian hull
bound), eta (kick defect of the carrier on retained mass), the initial interpolation error.

usage: exp06_stability_bound.py IC -> results/stability_bound_<ic>.json      (PM 128, N_s = 512, n = 128)"""
import sys

import numpy as np

import common
from maker import kernels as K
from maker.bounds import KERNEL_LIP, hessian_hull, mixed_density
from maker.hybrid import Hybrid
from maker.ics import make_ic
from maker.nbody import LeanNBody
from maker.policy import frozen_causal
from maker.sheet_level import NODE_OFFS

NG, N, DT = 128, 512, 0.01


def main(icn):
    ic = make_ic(icn)
    h, nb = Hybrid(ic, 128, NG, 4, policy=frozen_causal(NG, N)), LeanNBody(ic, N, NG)
    Z = nb.z.reshape(N, N, 4)
    e = h.lattice() - Z
    bx, bp = (float(np.sqrt((e[..., s] ** 2).sum(-1).mean())) for s in (slice(0, 2), slice(2, 4)))
    rows, src = [], 0.0
    for k in range(1, 301):
        # quantities of the field used by the next kick, at the current positions
        r23, r32 = np.zeros((NG, NG)), np.zeros((NG, NG))
        eta2 = 0.0
        for s in h.levels:
            if s.n_active:
                q = np.stack(np.broadcast_arrays(((s.tI[:, None] * 8 + NODE_OFFS) * s.h)[:, :, None], ((s.tJ[:, None] * 8 + NODE_OFFS) * s.h)[:, None, :]), -1)
                x = (q + np.moveaxis(s.D[:, :2], 1, -1)).reshape(-1, 2).copy()
                a = np.empty_like(x)
                K.gather_points(h.f.phi_pad, x, a)
                D = np.concatenate([s.D[:, :2], np.moveaxis(a.reshape(q.shape), -1, 1)], 1)
                z = s.sample(np.arange(s.n_active), D=np.ascontiguousarray(D)).reshape(-1, 4)
                a = np.empty((len(z), 2))
                K.gather_points(h.f.phi_pad, z, a)
                eta2 += float(((z[:, 2:] - a) ** 2).sum()) * h.mass
                mixed_density(z, r23, r32)
        for w in h.swarms:
            mixed_density(w.z, r23, r32)
        M = max(r23.max(), r32.max()) * h.mass * NG ** 2
        L = hessian_hull(h.f.phi)
        kap = 0.5 * DT if k == 1 else DT                         # (a policy sync only splits the same kick in two halves)
        Mbar = min(M + KERNEL_LIP * NG ** 3 * bx, 0.5 * NG ** 2)  # the largest value the kernels allow
        bp = bp + kap * ((L + Mbar) * bx + np.sqrt(eta2))
        bx = bx + DT * bp
        src += kap * np.sqrt(eta2)
        h.step(DT)
        nb.step(DT)
        if k % 10 == 0:
            nb2 = nb.z[:, :2].reshape(N, N, 2)
            hx = np.empty((N, N, 2))
            for s in h.levels:
                for q0 in range(0, s.n_active, 64):
                    sel = np.arange(q0, min(q0 + 64, s.n_active))
                    st = s.sample(sel).reshape(len(sel), s.nq, s.nq, 4)
                    for m, i in enumerate(sel):
                        hx[s.aI[i] * s.nq:(s.aI[i] + 1) * s.nq, s.aJ[i] * s.nq:(s.aJ[i] + 1) * s.nq] = st[m, ..., :2]
            for w in h.swarms:
                st = w.z.reshape(len(w.I), w.nq, w.nq, 4)
                for m in range(len(w.I)):
                    hx[w.I[m] * w.nq:(w.I[m] + 1) * w.nq, w.J[m] * w.nq:(w.J[m] + 1) * w.nq] = st[m, ..., :2]
            E = float(np.sqrt(((hx - nb2) ** 2).sum(-1).mean()))
            rows.append(dict(t=round(k * DT, 3), measured=E, bound=bx, Lambda=float(L), M=float(M), eta=float(np.sqrt(eta2)), source=src,
                             released=h.released_fraction()))
            if k % 50 == 0:
                print(icn, " ".join(f"{q} {v:.3g}" for q, v in rows[-1].items()), flush=True)
            assert E <= bx, "bound violated"
    common.save(f"stability_bound_{icn}.json", dict(meta=common.metadata(), ic=icn, ng=NG, n_side=N, n=128, rows=rows))


if __name__ == "__main__":
    main(sys.argv[1])
