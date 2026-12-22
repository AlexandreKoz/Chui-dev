"""Paths, metadata, atomic JSON, RSS helpers for the experiment drivers."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import resource
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)
RESULTS = os.path.join(ROOT, "results")
DATA = os.environ.get("MAKER_DATA", "/tmp/maker_data")      # regenerable references: never tracked


CORE = ("hybrid.py", "ics.py", "kernels.py", "nbody.py", "policy.py", "sheet_level.py")     # what the gate arms execute


def source_hash():
    h = hashlib.sha256()
    for f in CORE:
        h.update(f.encode())
        with open(os.path.join(SRC, "maker", f), "rb") as fh:
            h.update(fh.read())
    return h.hexdigest()[:16]


def metadata(**extra):
    import numba
    import numpy
    import scipy
    with open("/proc/cpuinfo") as f:
        cpu = next((ln.split(":")[1].strip() for ln in f if ln.startswith("model name")), "?")
    m = dict(command=" ".join(sys.argv), python=platform.python_version(), numpy=numpy.__version__, scipy=scipy.__version__,
             numba=numba.__version__, cpu=cpu, cpu_count=os.cpu_count(), numba_threads=numba.get_num_threads(),
             source_sha256_16=source_hash(), timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    m.update(extra)
    return m


def save(name, obj, indent=1):
    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, name)
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f, indent=indent, default=float, separators=None if indent else (",", ":"))
        f.write("\n")
    os.replace(path + ".tmp", path)


def load(name, default=None):
    path = os.path.join(RESULTS, name)
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return default


def peak_rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def current_rss_mb():
    with open("/proc/self/statm") as f:
        return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2 ** 20
