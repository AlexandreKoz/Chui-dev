"""Ownership, transfers, shared field, liveness, rollback, restart: exercised through the production path."""
import numpy as np
import pytest

from maker import kernels as K
from maker.hybrid import Hybrid, TransferError
from maker.ics import make_ic
from maker.nbody import LeanNBody

IC = make_ic("stress")
N, NG, SUB, DT = 64, 32, 4, 0.02
ALL = np.argwhere(np.ones((N // 8, N // 8)))
PART = [(i, j) for i in (7, 0, 1) for j in (6, 7, 0)]            # wraps both periodic seams


def new(**kw):
    return Hybrid(IC, N, NG, SUB, validate="full", **kw)


def advance(r, k):
    for _ in range(k):
        r.step(DT)
    return r


def snapshot(h):
    out = [h.f.phi_pad.copy(), h.f.rho.copy()]
    for s in h.levels:
        out += [s.D.copy(), s.E.copy(), s.active.copy(), s.slot.copy()]
    for w in h.swarms:
        out += [w.z.copy(), w.I.copy(), w.J.copy()]
    return out


def same(a, b):
    return len(a) == len(b) and all(np.array_equal(x, y) for x, y in zip(a, b))


def test_all_release_is_the_particle_method():
    """Released at t = 0 the hybrid IS the lean N-body run (up to the carrier error of the initial data)."""
    h, nb = new(), LeanNBody(IC, N * SUB, NG)
    r = h.release(ALL)
    assert r["status"] == "committed" and h.ledger() == (0, (N * SUB) ** 2)
    assert h.levels[0].n_live == 0 and h.levels[0].D.size == 0   # sheet storage is really gone
    assert h.state_bytes() < 1.05 * nb.state_bytes()
    z0 = nb.z.reshape(N * SUB, -1, 4)
    e0 = np.abs(h.lattice() - z0).max()
    assert e0 < 2e-8
    advance(h, 40), advance(nb, 40)
    nb.sync()
    assert np.abs(h.lattice() - nb.z.reshape(N * SUB, -1, 4)).max() < 10 * e0


def test_all_release_with_identical_atoms_reproduces_nbody_to_roundoff():
    h, nb = new(), LeanNBody(IC, N * SUB, NG)
    h.release(ALL)
    w = h.swarms[0]                                              # same atoms, different storage order
    lat = nb.z.reshape(N * SUB, -1, 4)
    nq = w.nq
    for k, (I, J) in enumerate(zip(w.I, w.J)):
        w.z[k * nq * nq:(k + 1) * nq * nq] = lat[I * nq:(I + 1) * nq, J * nq:(J + 1) * nq].reshape(-1, 4)
    h.solve_field()
    advance(h, 40), advance(nb, 40)
    nb.sync()
    assert np.abs(h.lattice() - nb.z.reshape(N * SUB, -1, 4)).max() < 1e-13


def test_zero_release_and_noop_requests():
    a, b = advance(new(), 20), new()
    for k in range(20):
        b.step(DT)
        if k == 9:
            assert b.release(np.empty((0, 2)))["status"] == "noop"
    assert np.abs(a.lattice() - b.lattice()).max() < 1e-15       # a sync only splits a merged kick
    assert b.ledger() == ((N * SUB) ** 2, 0)


def test_partial_release_event_identities():
    h = advance(new(), 30)
    h.sync()
    before, rho0 = h.integrals(), h.f.rho.copy()
    lat = h.lattice()
    r = h.release(PART)
    assert r["status"] == "committed" and r["tiles"] == 9 and r["samples"] == 9 * 32 ** 2
    assert np.array_equal(h.lattice(), lat)                      # the atoms ARE the old samples, bit for bit
    after = h.integrals()
    h.solve_field()
    assert np.abs(h.f.rho - rho0).max() < 1e-12
    assert abs(h.f.rho.mean() - 1.0) < 1e-14
    for k in ("Px", "Py", "K", "U", "mass"):
        assert abs(after[k] - before[k]) < 1e-15, k
    assert abs(h.integrals()["U"] - before["U"]) < 1e-15
    assert r["deposit_residual"] < 1e-12 and r["rho_residual"] < 1e-12
    assert (h.owner_map() == 1).all() and h.mass > 0
    assert sum(h.ledger()) == (N * SUB) ** 2


def test_repeated_and_foreign_requests():
    h = advance(new(), 5)
    h.release(PART)
    s0 = snapshot(h)
    r = h.release(PART)                                          # everything already released
    assert r["status"] == "noop" and r["rejected"] == 9 and same(s0, snapshot(h))
    r = h.release(PART + [(4, 4), (4, 4)])                       # 9 stale, one new, one duplicate
    assert r["tiles"] == 1 and r["rejected"] == 10
    with pytest.raises(ValueError):
        h.release([(8, 0)])
    with pytest.raises(ValueError):
        h.release([(-1, 0)])
    assert (h.owner_map() == 1).all()


def test_release_does_not_touch_retained_tiles():
    """Lemma L1: retained samples, nodes and sentinels are bitwise unchanged by a release."""
    h = advance(new(), 25)
    h.sync()
    s = h.levels[0]
    samples = {(i, j): s.sample(np.array([k])) for k, (i, j) in enumerate(zip(s.aI, s.aJ))}
    h.release(PART)
    s = h.levels[0]
    for k, key in enumerate(zip(s.aI, s.aJ)):
        assert np.array_equal(s.sample(np.array([k])), samples[key])


def test_dead_geometry_is_unread():
    """Storage outside active + ring is freed and never needed: a run whose dead tiles are poisoned
    before the release gives bitwise the same evolution; the retained ring is needed (counter-check)."""
    def run(poison):
        h = advance(new(), 10)
        h.sync()
        s = h.levels[0]
        k = ALL[ALL[:, 0] < 5]                                   # keep block rows 5, 6, 7 -> ring rows 4 and 0
        z = h.swarms
        h.release(k)
        t = h.levels[0]
        assert t.n_active == 24 and t.n_live == 40 and len(z) == 0
        if poison == "ring":
            ghost = ~t.active[t.tI, t.tJ]
            t.D[ghost] += 1e-3
        advance(h, 20)
        del s
        return h.lattice()
    a, b, c = run(None), run(None), run("ring")
    assert np.array_equal(a, b) and np.isfinite(a).all()
    assert np.abs(a - c).max() > 1e-6


def test_ghosts_carry_no_mass():
    h = new()
    h.release(ALL[ALL[:, 0] < 5])
    r = np.zeros_like(h.f.rho_pad)
    h._deposit_all(r)
    assert abs(r.sum() - 1.0) < 1e-13
    r[:] = 0.0
    h.levels[0].deposit(r, h.mass)
    assert abs(r.sum() - 24 / 64) < 1e-13


@pytest.mark.parametrize("stage", ["sampled", "validated"])
@pytest.mark.parametrize("kind", ["release", "refine"])
def test_failure_injection_rolls_back(stage, kind):
    a = advance(Hybrid(IC, N, NG, SUB, max_level=1, validate="full"), 12)
    b = advance(Hybrid(IC, N, NG, SUB, max_level=1, validate="full"), 12)
    a.sync(), b.sync()
    s0, j0 = snapshot(a), len(a.journal)
    a.fail_at = stage
    with pytest.raises(TransferError):
        getattr(a, kind)(PART)
    a.fail_at = None
    assert same(s0, snapshot(a)) and len(a.journal) == j0
    advance(a, 8), advance(b, 8)
    assert np.array_equal(a.lattice(), b.lattice())              # the run continues as if nothing had happened


def test_corrupted_sample_is_refused():
    h = advance(new(), 3)
    h.sync()
    s = h.levels[0]
    s.D[s.slot[0, 0], 0, 3, 3] = np.nan
    with pytest.raises(TransferError):
        h.release([(0, 0)])
    assert h.ledger() == ((N * SUB) ** 2, 0) and not h.swarms


def test_budget_denial_leaves_state():
    h = advance(new(), 3)
    h.sync()
    h.byte_budget = h.state_bytes() + 1000
    s0 = snapshot(h)
    assert h.release(PART)["status"] == "denied_budget"
    assert same(s0, snapshot(h)) and h.ledger()[1] == 0


def test_restart_across_release_is_bitwise(tmp_path):
    def script(h, a, b):
        for k in range(a, b):
            h.step(DT)
            if k == 12:
                h.release(PART)
            if k == 20:
                h.release([(3, 3)])
        return h
    full = script(new(), 0, 30)
    for cut in (12, 13, 17):                                     # before, just after, and between events; pending half kick stored
        h = script(new(), 0, cut)
        h.save(tmp_path / "c.npz")
        g = Hybrid.load(tmp_path / "c.npz")
        assert g._lag == h._lag and (g.n_side, g.step_count) == (h.n_side, h.step_count)
        script(g, cut, 30)
        assert np.array_equal(g.lattice(), full.lattice()) and np.array_equal(g.f.rho, full.f.rho)
        assert [r["status"] for r in g.journal] == [r["status"] for r in full.journal]


def test_release_order_is_deterministic():
    a, b = advance(new(), 6), advance(new(), 6)
    a.release(PART)
    b.release(PART[::-1])
    assert same(snapshot(a), snapshot(b))
    advance(a, 10), advance(b, 10)
    assert np.array_equal(a.lattice(), b.lattice())


def test_interface_after_evolution():
    """After release both sides are characteristics of one field.  At the interface the sheet samples and
    massless tracers started on them stay together within the carrier defect; no interface growth."""
    h = advance(new(), 25)
    h.release(ALL[ALL[:, 0] < 4])
    h.sync()
    s = h.levels[0]
    edge = np.nonzero((s.aI == 4) | (s.aI == 7))[0]              # tiles touching released neighbours
    mid = np.nonzero((s.aI == 5) | (s.aI == 6))[0]
    tr = {k: s.sample(v).reshape(-1, 4) for k, v in (("edge", edge), ("mid", mid))}
    for _ in range(25):
        phi = h.f.phi_pad.copy()
        kap = DT if h._lag else 0.5 * DT
        h.step(DT)
        for z in tr.values():
            K.kick_particles(phi, z, kap)
            z[:, :2] += DT * z[:, 2:]
    e = {k: np.abs(h.levels[0].sample(v).reshape(-1, 4)[:, :2] - tr[k][:, :2]).max() for k, v in (("edge", edge), ("mid", mid))}
    assert e["edge"] < 3 * max(e["mid"], 1e-9) and e["edge"] < 1e-4


def test_refinement_ownership_and_invariance():
    h = advance(Hybrid(IC, N, NG, SUB, max_level=1, validate="full"), 15)
    h.sync()
    lat, i0 = h.lattice(), h.integrals()
    s = h.levels[0]
    tol = np.abs(h.lattice() - lat).max() + 5e-6
    rec, bad = h.refine([(3, 3), (3, 4), (4, 3)])
    assert rec["status"] == "committed" and len(bad) == 0 and h.levels[1].n_active == 12
    assert (h.owner_map() == 1).all() and sum(h.ledger()) == (N * SUB) ** 2
    assert np.abs(h.lattice() - lat).max() < tol                 # representation error only
    assert abs(h.integrals()["K"] - i0["K"]) < 1e-9
    # coincident nodes are copied, not interpolated
    c = h.levels[1]
    q = c.slot[7, 7]
    assert np.array_equal(c.D[q][:, ::2, ::2], h_parent(s, 7, 7))
    # a refined tile cannot be refined again from the parent; the child level can be released
    assert h.refine([(3, 3)])[0]["status"] == "noop"
    r = h.release([(6, 6), (7, 7)], level=1)
    assert r["samples"] == 2 * 16 ** 2 and (h.owner_map() == 1).all()
    advance(h, 10)
    assert np.isfinite(h.lattice()).all()


def h_parent(s, I, J):
    a, b = (I % 2) * 4, (J % 2) * 4
    return s.D[s.slot[I // 2, J // 2], :, a:a + 4, b:b + 4]


def test_refinement_needs_the_parent_carrier():
    h = advance(Hybrid(IC, N, NG, SUB, max_level=1, validate="full"), 5)
    h.release([(2, 2)])
    rec, bad = h.refine([(2, 3), (5, 5)])
    assert rec["tiles"] == 1 and bad.tolist() == [[2, 3]]        # its child ring would need the released parent
    assert (h.owner_map() == 1).all()


def test_common_field_solve_counts():
    h = advance(new(), 4)
    h.release(PART)
    n = h.f.n_solves
    advance(h, 7)
    assert h.f.n_solves - n == 7                                 # one shared Poisson solve per step


def test_against_frozen_sheet():
    """Uniform sheet: local carrier + tiles against the frozen global-periodic-quintic solver."""
    from shadapt.sheet import AdaptiveSheet
    from shadapt.solver import AdaptiveVP, Quadrature
    a = AdaptiveVP(AdaptiveSheet.from_ic(IC, 64, B=8, lmax=0, k=5), 64, Quadrature("lattice", 4))
    b = Hybrid(IC, 64, 64, 4)
    nb = LeanNBody(IC, 256, 64)
    for _ in range(100):
        a.step(0.01), b.step(0.01), nb.step(0.01)
    rho_a, rho_b = a.rho, b.f.rho
    d_ab, d_b = np.abs(rho_a - rho_b).max(), np.abs(rho_b - nb.f.rho).max()
    ea, eb = a.conserved(), b.integrals()
    assert d_ab < max(2 * d_b, 2e-6)
    assert abs(ea["E"] - eb["E"]) < 1e-9 * abs(ea["K"]) + 1e-13
