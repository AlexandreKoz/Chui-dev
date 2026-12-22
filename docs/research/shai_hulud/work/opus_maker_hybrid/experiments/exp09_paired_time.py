"""Supplementary timing for a noisy shared machine (added after seeing the scatter of the pre-registered protocol).

The arms advance alternately, one step each, in ONE process; every step is timed separately and the order alternates.
Slow phases of the host then hit all arms alike.  Reported: ratio of the summed step times and of the sums of per-step minima
over repeats (each step index does identical work in every repeat, so the minimum estimates the undisturbed cost).

usage: exp09_paired_time.py IC NG N REPEATS [tol_factor] [v2]  -> results/paired_time.json"""
import sys
import time

import numpy as np

import common
from arm import build, warmup


def main(ic, ng, n, reps, tf=1.0, sent=None):
    pol = dict(causal=dict(tol_factor=tf))
    base = dict(ic=ic, ng=ng, dt=0.01, T=3.0)
    specs = dict(nbody=dict(base, kind="nbody", N=n), sheet=dict(base, kind="hybrid", n=n // 4, sub=4, policy=None),
                 causal=dict(base, kind="hybrid", n=n // 4, sub=4, policy=pol))
    if sent:
        specs["causal"]["sent"] = sent
    for s in specs.values():
        warmup(s)
    W = {a: np.zeros((reps, 301)) for a in specs}
    for r in range(reps):
        runs = {}
        for a, s in specs.items():
            t0 = time.perf_counter()
            runs[a] = build(s)
            W[a][r, 0] = time.perf_counter() - t0
        for k in range(1, 301):
            for a in (list(specs) if k % 2 else list(specs)[::-1]):
                t0 = time.perf_counter()
                runs[a].step(0.01)
                W[a][r, k] = time.perf_counter() - t0
        print(f"{ic} pm{ng} N{n} tf{tf:g}{' v2' if sent else ''} rep {r}:", {a: round(float(W[a][r].sum()), 2) for a in W},
              "ratio causal %.3f sheet %.3f" % (W["causal"][r].sum() / W["nbody"][r].sum(), W["sheet"][r].sum() / W["nbody"][r].sum()), flush=True)
    lo = {a: W[a].min(axis=0) for a in W}
    cum = lambda a, k: float(lo[a][:k + 1].sum())
    out = dict(total_s={a: W[a].sum(1).tolist() for a in W}, min_s={a: float(lo[a].sum()) for a in W},
               ratio_causal=[float(v) for v in W["causal"].sum(1) / W["nbody"].sum(1)], ratio_sheet=[float(v) for v in W["sheet"].sum(1) / W["nbody"].sum(1)],
               ratio_causal_min=cum("causal", 300) / cum("nbody", 300), ratio_sheet_min=cum("sheet", 300) / cum("nbody", 300),
               ratio_causal_min_by_horizon={str(t): cum("causal", int(100 * t)) / cum("nbody", int(100 * t)) for t in (1.0, 1.5, 2.0, 2.5, 3.0)},
               cpu_split={k: round(v, 3) for k, v in runs["causal"].cpu.items()}, released=runs["causal"].released_fraction())
    print("  min-based ratio causal %.3f sheet %.3f" % (out["ratio_causal_min"], out["ratio_sheet_min"]), out["ratio_causal_min_by_horizon"], flush=True)
    db = common.load("paired_time.json", dict(runs={}))
    db["meta"] = common.metadata()
    db["runs"][f"{ic}/pm{ng}/N{n}/tf{tf:g}" + ("/v2" if sent else "")] = out
    common.save("paired_time.json", db)


if __name__ == "__main__":
    a = sys.argv
    main(a[1], int(a[2]), int(a[3]), int(a[4]), float(a[5]) if len(a) > 5 else 1.0, [1.3, 5.7] if len(a) > 6 else None)
