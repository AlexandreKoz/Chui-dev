"""One arm in one process.

usage: arm.py score|time SPEC_JSON
SPEC: {"ic","ng","dt","T", "kind":"nbody","N"} or {"kind":"hybrid","n","sub","policy":null|{"fixed":t}|{"causal":{...}}}

time   set-up + 'T/dt' steps + final sync, nothing else; prints wall, CPU and memory.  No reference exists
       in the process.  Kernels are compiled/loaded by a tiny warm-up run first; the resident-set high-water
       mark is reset after the warm-up, so `peak_rss_mb` is the absolute peak of the arm itself (interpreter
       and libraries included) and `incr_rss_mb` the increase over the resident set before set-up.
score  same run, with snapshots; the reference is opened only after the last step."""
import json
import os
import sys
import time

import numpy as np

import common
from maker.hybrid import Hybrid
from maker.ics import make_ic
from maker.nbody import LeanNBody
from maker.policy import FixedTime, frozen_causal

SNAPS = (1.0, 1.5, 2.0, 2.5, 3.0)


def tag(s):
    if s["kind"] == "nbody":
        a = f"nbody_N{s['N']}"
    else:
        a = f"n{s['n']}s{s['sub']}"
        p = s.get("policy")
        if p is None:
            a = "sheet_" + a
        elif "fixed" in p:
            a = f"fixed{p['fixed']}_" + a
        else:
            a = f"{s.get('name', 'causal')}_" + a
    return f"{s['ic']}/pm{s['ng']}/{a}" + ("" if s["dt"] == 0.01 else f"_dt{s['dt']}") + ("" if s["T"] == 3.0 else f"_T{s['T']}")


def build(s):
    ic = make_ic(s["ic"])
    if s["kind"] == "nbody":
        return LeanNBody(ic, s["N"], s["ng"])
    p = s.get("policy")
    if p is None:
        pol = None
    elif "fixed" in p:
        pol = FixedTime(p["fixed"])
    else:
        pol = frozen_causal(s["ng"], s["n"] * s["sub"], **p["causal"])
    return Hybrid(ic, s["n"], s["ng"], s["sub"], policy=pol, max_level=s.get("max_level", 0), **({"sent": s["sent"]} if "sent" in s else {}))


def warmup(s):
    """Load every compiled kernel the arm can reach."""
    w = dict(s, ng=32)
    if s["kind"] == "nbody":
        w["N"] = 32
    else:
        w.update(n=32)
        if s.get("policy") and "fixed" in s["policy"]:
            w["policy"] = dict(fixed=0.02)
    r = build(w)
    if getattr(r, "policy", None) is not None and hasattr(r.policy, "p"):
        r.policy.p.update(interval=1, tol=1e-7)
    for _ in range(4):
        r.step(0.01)
    r.sync()


def vm(key):
    with open("/proc/self/status") as f:
        for ln in f:
            if ln.startswith(key):
                return int(ln.split()[1]) / 1024.0


def main(mode, s):
    warmup(s)
    n = round(s["T"] / s["dt"])
    out = dict(spec=s, tag=tag(s), mode=mode, meta=common.metadata())
    if mode == "time":
        with open("/proc/self/clear_refs", "w") as f:           # reset the resident high-water mark
            f.write("5")
        rss0 = vm("VmRSS")
        at = {}
        w0, c0 = time.perf_counter(), time.process_time()
        r = build(s)
        w1 = time.perf_counter()
        marks = {round(t / s["dt"]): t for t in SNAPS}
        for k in range(1, n + 1):
            r.step(s["dt"])
            if k in marks:
                at[str(marks[k])] = [time.perf_counter() - w0, vm("VmHWM"), vm("VmRSS")]
        r.sync()
        w2, c2 = time.perf_counter(), time.process_time()
        out.update(wall_s=w2 - w0, setup_s=w1 - w0, cpu_s=c2 - c0, rss_before_mb=rss0, peak_rss_mb=vm("VmHWM"), incr_rss_mb=vm("VmHWM") - rss0,
                   at={k: dict(wall_s=v[0], peak_rss_mb=v[1], rss_mb=v[2]) for k, v in at.items()})
        out.update(cost(r))
        return out
    from score import label_subset, moments, stream_stats
    r = build(s)
    snaps = {}
    i0 = r.integrals()
    for k in range(1, n + 1):
        r.step(s["dt"])
        t = round(k * s["dt"], 10)
        if t in SNAPS or t in s.get("extra_snaps", []):
            c = dict(integrals=r.integrals())
            c.update(cost(r))
            c["streams"] = stream_stats(r)
            snaps[t] = (c, label_subset(r), r.f.rho.copy(), moments(r))
    out["integrals0"] = i0
    if hasattr(r, "journal"):
        out["journal"] = [{k: v for k, v in j.items() if k != "info"} for j in r.journal]
        out["policy_history"] = r.policy.history if r.policy is not None and hasattr(r.policy, "history") else None
    from score import Reference
    ref = Reference(s["ic"], s["ng"], dt=s["dt"])
    out["reference"] = ref.name
    out["snaps"] = {}
    for t, (c, sub, rho, mom) in snaps.items():
        if t in SNAPS:
            c["err"] = ref.score(t, sub, rho, mom)
        out["snaps"][str(t)] = c
    return out


def cost(r):
    if hasattr(r, "z"):
        return dict(particle_steps=r.particle_steps, state_bytes=r.state_bytes(), field_solves=r.f.n_solves, particles=len(r.z))
    led = r.ledger()
    return dict(work=dict(r.work), cpu_split={k: round(v, 4) for k, v in r.cpu.items()}, field_solves=r.f.n_solves, released=r.released_fraction(),
                ledger=list(led), **r.counts())


if __name__ == "__main__":
    s = json.loads(sys.argv[2])
    s.setdefault("dt", 0.01)
    s.setdefault("T", 3.0)
    res = main(sys.argv[1], s)
    path = os.path.join(common.DATA, "arms", sys.argv[1])
    os.makedirs(path, exist_ok=True)
    f = os.path.join(path, res["tag"].replace("/", "__") + (f"__r{sys.argv[3]}" if len(sys.argv) > 3 else "") + ".json")
    with open(f + ".tmp", "w") as h:
        json.dump(res, h, default=float)
    os.replace(f + ".tmp", f)
    if sys.argv[1] == "time":
        print(f"{res['tag']:44s} wall {res['wall_s']:.2f} cpu {res['cpu_s']:.2f} peak {res['peak_rss_mb']:.0f} MB (+{res['incr_rss_mb']:.0f})", flush=True)
    else:
        e = res["snaps"].get(str(s["T"]), {}).get("err", {})
        print(f"{res['tag']:44s} " + " ".join(f"{k} {e[k]:.2e}" for k in ("x_rms", "p_rms", "rho_rel_l2", "force_rel_l2", "s_rel", "f_rel") if k in e), flush=True)
