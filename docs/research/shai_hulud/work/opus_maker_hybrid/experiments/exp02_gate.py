"""Resumable gate driver.  One subprocess per arm, atomic arm files in $MAKER_DATA/arms, compact summary in results/.

usage: exp02_gate.py score STAGE [NPROC]     accuracy arms (deterministic; may share the machine)
       exp02_gate.py time STAGE [REPEATS]    timing arms, strictly one at a time, interleaved by repeat
       exp02_gate.py summary                 -> results/gate_{score,time}.json"""
import glob
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import common
from arm import tag

HERE = os.path.dirname(os.path.abspath(__file__))
C = dict(causal={})


def nb(ic, ng, N, **k):
    return dict(ic=ic, ng=ng, kind="nbody", N=N, **k)


def hy(ic, ng, n, sub, policy=None, name=None, **k):
    s = dict(ic=ic, ng=ng, kind="hybrid", n=n, sub=sub, policy=policy, **k)
    if name:
        s["name"] = name
    return s


def core(ic, ng, N, **k):
    """lean N-body, never-released sheet, causal hybrid on one sample lattice."""
    return [nb(ic, ng, N, **k), hy(ic, ng, N // 4, 4, **k), hy(ic, ng, N // 4, 4, C, **k)]


STAGES = {}
for _ic in ("stress", "local"):
    STAGES[f"screen_{_ic}"] = (core(_ic, 128, 512) + [nb(_ic, 128, N) for N in (256, 768, 1024)]
                               + [hy(_ic, 128, 128, 4, dict(fixed=t)) for t in (0.5, 1.0, 1.5, 2.0, 2.5)]
                               + [hy(_ic, 128, 256, 2), hy(_ic, 128, 64, 8, C)]
                               + [hy(_ic, 128, 128, 4, dict(causal=dict(tol_factor=0.25)), "tight"),
                                  hy(_ic, 128, 128, 4, dict(causal=dict(ms_lead=0.0, seed=0.0)), "defect_only"),
                                  hy(_ic, 128, 128, 4, dict(causal=dict(use_defect=False)), "geometry_only"),
                                  hy(_ic, 128, 128, 4, dict(causal=dict(refine=True)), "refine", max_level=1)])
    STAGES[f"main_{_ic}"] = (core(_ic, 256, 1024) + [nb(_ic, 256, N) for N in (512, 768, 1536)]
                             + [hy(_ic, 256, 512, 2), hy(_ic, 256, 256, 4, dict(fixed=2.0)),
                                hy(_ic, 256, 256, 4, dict(causal=dict(tol_factor=0.25)), "tight")])
    STAGES[f"density_{_ic}"] = [nb(_ic, 256, 256), nb(_ic, 256, 2048), hy(_ic, 256, 64, 4, C), hy(_ic, 256, 128, 4, C), hy(_ic, 256, 128, 8, C),
                                hy(_ic, 256, 512, 4, C), hy(_ic, 256, 256, 2, C), hy(_ic, 256, 256, 8, C)]
    STAGES[f"fine_{_ic}"] = core(_ic, 512, 2048)
    STAGES[f"core_{_ic}"] = core(_ic, 256, 1024)                # extra timing repeats of the three decisive arms
    STAGES[f"dt_{_ic}"] = core(_ic, 128, 512, dt=0.005)

V2 = [1.3, 5.7]                                                  # POST HOC: off-symmetry sentinel phases
for _ic in ("stress", "local"):
    STAGES[f"v2cal_{_ic}"] = [hy(_ic, 256, 256, 4, dict(causal=dict(tol_factor=f)), f"v2tol{f}", sent=V2) for f in (1.0, 0.25, 0.0625)]
    STAGES[f"v1tol_{_ic}"] = [hy(_ic, 256, 256, 4, dict(causal=dict(tol_factor=0.0625)), "v1tol0.0625")]

STAGES["web"] = core("web", 256, 1024)                            # EXPERIMENT_PLAN addendum 1


def path(mode, s, r=None):
    s = {"dt": 0.01, "T": 3.0, **s}
    return os.path.join(common.DATA, "arms", mode, tag(s).replace("/", "__") + ("" if r is None else f"__r{r}") + ".json")


def fresh(p):
    """An arm file counts only if it was made by the current source."""
    if not os.path.exists(p):
        return False
    with open(p) as f:
        return json.load(f)["meta"]["source_sha256_16"] == common.source_hash()


def launch(mode, s, r=None):
    if fresh(path(mode, s, r)):
        return
    cmd = [sys.executable, os.path.join(HERE, "arm.py"), mode, json.dumps(s)] + ([] if r is None else [str(r)])
    q = subprocess.run(cmd, capture_output=True, text=True, cwd=HERE)
    print((q.stdout.strip() or "FAILED " + json.dumps(s) + q.stderr[-1500:]), flush=True)


def rounded(o):
    """Seven significant digits: compact files."""
    if isinstance(o, float):
        return float(f"{o:.7g}")
    if isinstance(o, dict):
        return {k: rounded(v) for k, v in o.items()}
    return [rounded(v) for v in o] if isinstance(o, list) else o


def summary(prefix="gate", only=None):
    """prefix, only: file name prefix and source hash filter (the pre-registered campaign and later code live apart)."""
    for mode in ("score", "time"):
        out = {}
        for p in sorted(glob.glob(os.path.join(common.DATA, "arms", mode, "*.json"))):
            with open(p) as f:
                d = json.load(f)
            key = os.path.basename(p)[:-5].replace("__", "/")
            if only and d["meta"]["source_sha256_16"] != only:
                continue
            d.pop("tag"), d.pop("mode")
            d["meta"] = {k: d["meta"][k] for k in ("source_sha256_16", "timestamp")}
            if "journal" in d:
                ev = [e for e in d.pop("journal") if e["status"] == "committed"]
                per = {}
                for e in ev:                                     # released tiles per 0.1 time unit and trigger class
                    per.setdefault(f"{e['t']:.1f}", {}).setdefault(e["kind"] + ":" + e["reason"], 0)
                    per[f"{e['t']:.1f}"][e["kind"] + ":" + e["reason"]] += e["tiles"]
                d["events"] = dict(n=len(ev), first=ev[0]["t"] if ev else None, last=ev[-1]["t"] if ev else None,
                                   max_deposit_residual=max([e.get("deposit_residual", 0.0) for e in ev], default=None),
                                   tiles_by_time=per)
                d.pop("policy_history")
            out[key] = d
        if out:
            common.save(f"{prefix}_{mode}.json", rounded(dict(meta=common.metadata(), arms=out)), indent=None)
            print(mode, len(out), "arms")


if __name__ == "__main__":
    if sys.argv[1] == "summary":
        summary(*sys.argv[2:])
    elif sys.argv[1] == "score":
        with ThreadPoolExecutor(int(sys.argv[3]) if len(sys.argv) > 3 else 1) as ex:
            list(ex.map(lambda s: launch("score", s), STAGES[sys.argv[2]]))
    else:
        for r in range(int(sys.argv[3]) if len(sys.argv) > 3 else 3):
            for s in STAGES[sys.argv[2]]:
                launch("time", s, r)
