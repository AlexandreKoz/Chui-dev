"""Audit of the Call 1 position metric: a spline interpolates its nodes, and nodes are true characteristics of
the run's field.  Scoring a uniform sheet at labels i/256 therefore samples nodes only when n is a multiple of
256 and is blind to the interpolation defect that the mass-bearing samples carry.

The FROZEN solver is run at PM 128; its carrier is scored (a) with the Call 1 function on the node lattice and
(b) at the midpoint labels where it deposits mass.  Reference: 1024^2 particles, labels i/1024.
-> results/scoring_audit.json"""
import numpy as np

import common
from maker.ics import make_ic
from maker.nbody import LeanNBody
from shadapt.sheet import AdaptiveSheet
from shadapt.solver import AdaptiveVP, Quadrature

NG = 128
ic = make_ic("stress")
ref = LeanNBody(ic, 1024, NG, offset=0.0)
a = {n: AdaptiveVP(AdaptiveSheet.from_ic(ic, n, B=8, lmax=0, k=5), NG, Quadrature("lattice", 512 // n)) for n in (128, 256)}
rows = []
for k in range(1, 301):
    ref.step(0.01)
    for r in a.values():
        r.step(0.01)
    if k in (100, 200, 250, 300):
        ref.sync()
        R = ref.z.reshape(1024, 1024, 4)[..., :2]
        for n, r in a.items():
            r.sync()
            row = dict(t=k / 100, n=n)
            for name, m, off in (("nodes", 128, 0), ("samples", 256, 1)):       # labels (4 m' + off) / 512 -> /1024
                q = (np.arange(m) * (512 // m) + 0.5 * off) / 512
                xi = np.stack(np.meshgrid(q, q, indexing="ij"), -1).reshape(-1, 2)
                (x,) = r.sh.evaluate(xi, "x")
                ij = np.rint(q * 1024).astype(int)
                e = np.asarray(x).reshape(m, m, 2) - R[np.ix_(ij, ij)]
                row[name] = float(np.sqrt((e ** 2).sum(-1).mean()))
            rows.append(row)
            print(row, flush=True)
common.save("scoring_audit.json", dict(meta=common.metadata(), ng=NG, reference="N-body 1024^2, labels i/1024, same PM", rows=rows))
