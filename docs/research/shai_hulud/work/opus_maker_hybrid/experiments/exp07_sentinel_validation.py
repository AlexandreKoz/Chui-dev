"""Is the sentinel signal the true carrier defect?  Offline truth: dense massless tracers (512^2 labels) that started
on the exact initial data and move in the run's OWN field.  Per tile: true rms / max defect of the never-released sheet,
sentinel defect now, and the look-ahead value against the true defect 0.2 later.  A classical truncation monitor
(sixth differences of the nodal displacement) is listed for contrast.

usage: exp07_sentinel_validation.py IC N [PHASE] -> results/sentinel_<ic>_n<N>.json (PM 128)"""
import sys

import numpy as np

import common
from maker import kernels as K
from maker import policy as P
from maker.hybrid import Hybrid
from maker.ics import make_ic
from maker.nbody import lattice_state
from maker.sheet_level import SENT_CELLS

NG, NS, DT = 128, 512, 0.01


def truncation_monitor(s):
    """max |delta^6 d| h-scaled over a tile and both axes (nodes of the tile and its neighbours), PM cells."""
    n = s.n
    d = np.empty((n, n, 2))
    for k, (I, J) in enumerate(zip(s.tI, s.tJ)):
        d[I * 8:I * 8 + 8, J * 8:J * 8 + 8] = np.moveaxis(s.D[k, :2], 0, -1)
    out = np.zeros((n, n))
    for ax in (0, 1):
        v = d
        for _ in range(3):
            v = np.roll(v, -1, ax) - 2 * v + np.roll(v, 1, ax)
        out = np.maximum(out, np.abs(v).max(-1))
    return out.reshape(s.nb, 8, s.nb, 8).max(axis=(1, 3)).ravel() * NG


def main(icn, n, phase=0.5):
    ic, nt = make_ic(icn), n // 8
    h, tr = Hybrid(ic, n, NG, NS // n, sent=[1 + phase, 6 - phase] if phase != 0.5 else SENT_CELLS), lattice_state(ic, NS, 0.5)
    rows, ahead = [], {}
    for k in range(1, 301):
        phi, kap = h.f.phi_pad.copy(), DT if h._lag else 0.5 * DT
        h.step(DT)
        K.kick_particles(phi, tr, kap)
        tr[:, :2] += DT * tr[:, 2:]
        if k % 10:
            continue
        ex = np.sqrt(((h.lattice() - tr.reshape(NS, NS, 4))[..., :2] ** 2).sum(-1)) * NG
        K.kick_particles(h.f.phi_pad, tr, 0.5 * DT)              # lattice() synchronized the run: same split for the tracers
        ex = ex.reshape(nt, NS // nt, nt, NS // nt)
        tmax, trms = ex.max(axis=(1, 3)).ravel(), np.sqrt((ex ** 2).mean(axis=(1, 3))).ravel()
        now, eta = P.predicted_defect(h, 0, 0.2, now=True)
        ahead[k + 20] = eta
        c = lambda a, b: float(np.corrcoef(np.log(a + 1e-14), np.log(b + 1e-14))[0, 1])
        r = dict(t=k * DT, true_rms=float(np.sqrt((trms ** 2).mean())), true_max=float(tmax.max()), sentinel_max=float(now.max()),
                 corr_sentinel=c(now, trms), corr_truncation=c(truncation_monitor(h.levels[0]), trms),
                 ratio_q05_50_95=[float(v) for v in np.quantile(now / tmax, (0.05, 0.5, 0.95))])
        if k in ahead:
            e0 = ahead.pop(k)
            r.update(corr_look_ahead=c(e0, tmax), look_ahead_ratio_q05_50_95=[float(v) for v in np.quantile(e0 / tmax, (0.05, 0.5, 0.95))])
        rows.append(r)
        if k % 50 == 0:
            print(icn, n, {a: (round(b, 3) if isinstance(b, float) and abs(b) > 1e-2 else b) for a, b in r.items() if not isinstance(b, list)},
                  [round(v, 2) for v in r["look_ahead_ratio_q05_50_95"]], flush=True)
    common.save(f"sentinel_{icn}_n{n}" + ("" if phase == 0.5 else f"_phase{phase}") + ".json", dict(phase=phase, meta=common.metadata(), ic=icn, ng=NG, n=n, n_side=NS, rows=rows))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), *(float(v) for v in sys.argv[3:]))
