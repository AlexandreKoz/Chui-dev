"""Scoring references: n^2 particles (node labels i/n) on the SAME PM grid, dt and force law.
OFFLINE ONLY: never read by a solver or a policy.

usage: exp01_reference.py IC NG N [DT]
writes $MAKER_DATA/ref_<ic>_ng<NG>_n<N>[_dt<DT>].npz and an entry in results/references.json.
Stored labels: m/4096 with m = 16 j + o, o in {1, 2, 4, 8} (those present on the n lattice): they
contain the midpoint labels of every arm lattice used in this mission."""
import fcntl
import hashlib
import os
import sys
import time

import numpy as np

import common
from maker.ics import make_ic
from maker.nbody import LeanNBody
from score import moments

SNAPS = (1.0, 1.5, 2.0, 2.5, 3.0)


def ref_name(ic, ng, n, dt=0.01):
    return f"ref_{ic}_ng{ng}_n{n}" + ("" if dt == 0.01 else f"_dt{dt}")


if __name__ == "__main__":
    ic, ng, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    dt = float(sys.argv[4]) if len(sys.argv) > 4 else 0.01
    tag = ref_name(ic, ng, n, dt)
    os.makedirs(common.DATA, exist_ok=True)
    path = os.path.join(common.DATA, tag + ".npz")
    if os.path.exists(path):
        print("exists", path)
        sys.exit(0)
    t0 = time.time()
    run = LeanNBody(make_ic(ic), n, ng, offset=0.0)
    out, cons = {}, {"0.0": run.integrals()}
    st = 4096 // n
    for k in range(1, round(SNAPS[-1] / dt) + 1):
        run.step(dt)
        t = round(k * dt, 10)
        if t in SNAPS:
            cons[str(t)] = run.integrals()
            z = run.z.reshape(n, n, 4)
            for o in (1, 2, 4, 8):
                if o % st == 0:
                    out[f"z_{t}_{o}"] = z[o // st::16 // st, o // st::16 // st].copy()
            out[f"rho_{t}"] = run.f.rho.copy()
            out.update({f"{k}_{t}": v for k, v in moments(run).items()})
            print(tag, t, round(time.time() - t0), "s", flush=True)
    tmp = path + ".tmp.npz"
    np.savez(tmp, **out)
    os.replace(tmp, path)
    with open(path, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    with open(os.path.join(common.DATA, "lock"), "w") as lk:       # several references may finish together
        fcntl.flock(lk, fcntl.LOCK_EX)
        db = common.load("references.json", {})
        db[tag] = dict(sha256=sha, wall_s=round(time.time() - t0, 1), integrals=cons, meta=common.metadata())
        common.save("references.json", db)
