"""Causal policy: state-only, prospective, deterministic, restartable; sentinels; geometry helpers."""
import builtins

import numpy as np
import pytest

from maker import kernels as K
from maker import policy as P
from maker.hybrid import Hybrid
from maker.ics import make_ic
from maker.sheet_level import NODE_OFFS, SENT_CELLS

IC = make_ic("stress")


def causal(**kw):
    return P.Causal(**{**dict(tol=1e-4, tau=0.2, interval=5, ms_lead=0.3, seed=0.3), **kw})


def run(steps, pol, n=64, ng=32, sub=4, dt=0.02, **kw):
    h = Hybrid(IC, n, ng, sub, policy=pol, **kw)
    for _ in range(steps):
        h.step(dt)
    return h


def test_policy_reads_state_only(monkeypatch):
    """No file access of any kind during a policy-driven run (no reference, no scoring data)."""
    run(100, causal())                                           # everything imported and compiled
    h = run(1, causal())

    def forbidden(*a, **k):
        raise AssertionError("file access during a policy-driven run")
    monkeypatch.setattr(builtins, "open", forbidden)
    monkeypatch.setattr(np, "load", forbidden)
    for _ in range(99):
        h.step(0.02)
    assert h.released_fraction() > 0.1 and (h.owner_map() == 1).all()
    ev = [r for r in h.journal if r["status"] == "committed"]
    assert len(ev) >= 3 and ev[0]["t"] < ev[-1]["t"]             # a genuine multi-event release


def test_policy_is_deterministic_and_restartable(tmp_path):
    a = run(100, causal())
    b = run(63, causal())
    b.save(tmp_path / "c.npz")
    g = Hybrid.load(tmp_path / "c.npz", policy=causal(tol=123.0))       # parameters come from the checkpoint
    for _ in range(37):
        g.step(0.02)
    assert np.array_equal(a.lattice(), g.lattice())
    assert [(r["step"], r["tiles"]) for r in a.journal] == [(r["step"], r["tiles"]) for r in g.journal]
    assert g.policy.p["tol"] == 1e-4 and len(g.policy.history) == len(a.policy.history)


def test_release_is_one_way():
    h, seen = Hybrid(IC, 64, 32, 4, policy=causal()), 0
    for _ in range(100):
        h.step(0.02)
        m = h.ledger()[1]
        assert m >= seen
        seen = m


def test_budget_partial_release_takes_the_largest_defects():
    h = run(60, None)
    h.sync()
    room = 5 * 32 ** 2 * 32 + h.levels[0].D.nbytes + h.levels[0].E.nbytes
    h.byte_budget = h.state_bytes() + room + 64
    eta = P.predicted_defect(h, 0, 0.2)
    s = h.levels[0]
    order = np.lexsort((s.aJ, s.aI, -eta))[:5]
    want = {(int(s.aI[k]), int(s.aJ[k])) for k in order}
    h.policy = causal(tol=float(np.sort(eta)[-9]), ms_lead=0.0, seed=0.0)      # 8 tiles above tolerance, room for 5
    h.policy.act(h)
    assert [r["status"] for r in h.journal] == ["denied_budget", "committed"]
    w = h.swarms[0]
    assert {(int(i), int(j)) for i, j in zip(w.I, w.J)} == want


def test_look_ahead_is_second_order_drift():
    h = run(40, None)
    h.sync()
    s, tau = h.levels[0], 0.17
    a = np.empty((64, 2))
    k = 5
    q = np.stack([np.repeat((s.tI[k] * 8 + NODE_OFFS) * s.h, 8), np.tile((s.tJ[k] * 8 + NODE_OFFS) * s.h, 8)], -1)
    d = s.D[k].reshape(4, 64).T
    K.gather_points(h.f.phi_pad, q + d[:, :2], a)
    D = s.D.copy()
    K.push_nodes(h.f.phi_pad, D, s.tI, s.tJ, s.h, NODE_OFFS, 0.5 * tau, tau)
    assert np.abs(D[k].reshape(4, 64).T[:, :2] - (d[:, :2] + tau * d[:, 2:] + 0.5 * tau ** 2 * a)).max() < 1e-15


def test_sentinel_measures_the_carrier_defect():
    """Defect at tau = 0 equals |sentinel - carrier| computed independently through `sample`, and
    ranks tiles like the true defect of dense tracers moved in the run's own field."""
    h = Hybrid(IC, 64, 64, 4)
    from maker.nbody import lattice_state
    tr = lattice_state(IC, 256, 0.5)
    for _ in range(150):
        phi, kap = h.f.phi_pad.copy(), 0.01 if h._lag else 0.005
        h.step(0.01)
        K.kick_particles(phi, tr, kap)
        tr[:, :2] += 0.01 * tr[:, 2:]
    now, _ = P.predicted_defect(h, 0, 0.2, now=True)
    s = h.levels[0]


    z = s.sample(np.arange(s.n_active), us=np.arange(8) + 0.5).reshape(-1, 8, 8, 4)[:, 1::4, 1::4]
    q = np.stack(np.broadcast_arrays((s.aI[:, None, None] * 8 + SENT_CELLS[None, :, None]) * s.h,
                                     (s.aJ[:, None, None] * 8 + SENT_CELLS[None, None, :]) * s.h), -1)
    e = np.linalg.norm(q + np.moveaxis(s.E[:, :2], 1, -1) - z[..., :2], axis=-1).max(axis=(1, 2)) * 64
    assert np.allclose(e, now, rtol=1e-9, atol=1e-12)
    err = np.linalg.norm(h.lattice()[..., :2] - tr.reshape(256, 256, 4)[..., :2], axis=-1) * 64
    true = err.reshape(8, 32, 8, 32).max(axis=(1, 3)).ravel()
    assert np.corrcoef(np.log(true), np.log(now))[0, 1] > 0.85


def test_time_to_caustic_and_folds():
    """Affine shear flow d = 0, p = -(q - c) A: det(1 - A t) vanishes at t = 1/a_max."""
    h = Hybrid(IC, 64, 32, 4)
    s = h.levels[0]
    I = (s.tI[:, None, None] * 8 + NODE_OFFS[None, :, None]) * s.h
    J = (s.tJ[:, None, None] * 8 + NODE_OFFS[None, None, :]) * s.h
    s.D[:, 0:2] = 0.0
    s.D[:, 2] = -(0.8 * I + 0.3 * J)
    s.D[:, 3] = -(0.3 * I + 0.1 * J)
    a = np.linalg.eigvalsh([[0.8, 0.3], [0.3, 0.1]]).max()
    dm, tc, fold, _ = P.strain(h, 0)
    inner = (s.aI > 0) & (s.aI < 7) & (s.aJ > 0) & (s.aJ < 7)    # (the affine field is not periodic)
    assert np.allclose(tc[inner], 1 / a) and np.allclose(dm[inner], 1.0) and not fold[inner].any()
    s.D[:, 0] = -1.5 * I                                         # x = -I/2: inverted orientation
    s.D[:, 2:] = 0.0
    dm, tc, fold, _ = P.strain(h, 0)
    assert np.allclose(dm[inner], -0.5) and fold[inner].all() and (tc[inner] == 0).all()


def test_proximity_sees_folds_of_both_owners():
    h = run(125, None)                                           # t = 2.5: folded core
    st = [P.strain(h, 0)]
    hit0, frac0 = P.multistream_proximity(h, st, 0.0, 1)
    assert 0 < hit0[0].mean() < 1 and frac0 > 0
    s = h.levels[0]
    folded = st[0][2].any(axis=1)
    h.release(np.stack([s.aI[folded], s.aJ[folded]], 1))
    st = [P.strain(h, 0)]
    assert not st[0][2].any()                                    # all folds are now in the released mass
    hit1, frac1 = P.multistream_proximity(h, st, 0.0, 1)
    assert frac1 > 0.5 * frac0 and hit1[0].any()


@pytest.mark.parametrize("ic", ["stress", "local"])
def test_scoring_labels(ic):
    """Offline scoring: the label subset of an arm is the same material as the reference labels."""
    import score
    from maker.nbody import LeanNBody
    f = make_ic(ic)
    for n_side, r in ((256, LeanNBody(f, 256, 32)), (256, Hybrid(f, 64, 32, 4)), (512, LeanNBody(f, 512, 32)), (768, LeanNBody(f, 768, 32))):
        o, st = score.label_subset(r)
        m = (16 * np.arange(256) + o) / 4096
        x, p, _ = f(np.stack(np.meshgrid(m, m, indexing="ij"), -1))
        assert np.abs(st - np.concatenate([x, p], -1)).max() < (1e-13 if isinstance(r, LeanNBody) else 1e-7)


def test_stream_count():
    import score
    q = np.stack(np.meshgrid(np.arange(64) / 64, np.arange(64) / 64, indexing="ij"), -1)
    assert (score.stream_count(q + 0.013, 32) == 1).all()
    a = 0.25                                                     # x = q + a sin(2 pi q): folds, 3 streams near q = 1/2
    x = q.copy()
    x[..., 0] += a * np.sin(2 * np.pi * q[..., 0]) + 0.0131
    x[..., 1] += 0.0037                                          # generic position: no cell centre on a triangle edge
    c = score.stream_count(x, 32)
    assert set(np.unique(c)) == {1, 3} and (c == c[:, :1]).all()
