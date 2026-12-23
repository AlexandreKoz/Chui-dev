"""Local quintic carrier: symbol bound, polynomial reproduction, locality; kernels against the frozen ones."""
import numpy as np
import pytest

from maker import kernels as K
from maker.ics import make_ic
from maker.nbody import LeanNBody
from maker.sheet_level import B, NODE_OFFS, SheetLevel, eval_matrix

from shadapt import kernels as F
from shadapt.solver import NBodyVP


def test_prefilter_symbol_bound():
    """|1 - lam G| <= 1.18 (e + 3e-8), e = rms interpolation-error symbol of the cardinal quintic spline, at all
    wavenumbers; and <= 4.3 e without the absolute floor."""
    th = np.linspace(0.05, np.pi, 4001)
    s = -4.0 * np.sin(th / 2) ** 2
    lam = 1 + s / 4 + s * s / 120
    G = K.fir_taps()[5] + 2 * sum(K.fir_taps()[5 + m] * np.cos(m * th) for m in range(1, 6))
    base = 1 - (np.sin(th / 2) / (th / 2)) ** 6 / lam
    alias = sum(((np.sin(th / 2) / ((th + 2 * np.pi * m) / 2)) ** 6 / lam) ** 2 for m in range(-6, 7) if m)
    err = np.sqrt(base ** 2 + alias)
    defect = np.abs(1 - lam * G)
    assert (defect / (err + 3e-8)).max() <= 1.18
    assert (defect / err).max() <= 4.3
    assert np.abs(G).max() <= 7.5                                # below the exact prefilter at Nyquist (1/lam = 7.5)


@pytest.mark.parametrize("deg", range(6))
def test_quintic_reproduction(deg):
    """The carrier on one tile reproduces x^a y^b, a, b <= 5, from its nine tiles of nodal data."""
    rng = np.random.default_rng(3)
    c = rng.normal(size=(deg + 1, deg + 1))

    def f(x, y):
        return np.polynomial.polynomial.polyval2d(*np.broadcast_arrays((x - 4) / 8, (y - 4) / 8), c)
    D = np.empty((9, 1, B, B))
    for a in range(3):
        for b in range(3):
            D[3 * a + b, 0] = f(NODE_OFFS[:, None] + 8 * (a - 1), NODE_OFFS[None, :] + 8 * (b - 1))
    C = np.empty((13, 13))
    K.tile_coefficients(D, np.arange(9).reshape(3, 3), K.fir_taps(), 0, np.empty((23, 23)), np.empty((13, 23)), C)
    u = np.sort(rng.uniform(0, 8, 17))
    M = eval_matrix(u)
    assert np.abs(M @ C @ M.T - f(u[:, None], u[None, :])).max() < 2e-11 * max(1, np.abs(D).max())


def test_carrier_convergence_order():
    ic, e = make_ic("stress"), []
    for n in (32, 64):
        s = SheetLevel.from_ic(ic, n, 2)
        z = s.sample(np.arange(s.n_active))
        q = np.stack([np.repeat((s.aI[:, None] * 8 + s.us[None]) * s.h, s.nq, 1), np.tile((s.aJ[:, None] * 8 + s.us[None]) * s.h, (1, s.nq))], -1)
        x, p, _ = ic(q)
        e.append(np.abs(np.concatenate([x, p], -1) - z).max())
    assert np.log2(e[0] / e[1]) > 5.3 and e[1] < 1e-7


def test_locality_bitwise():
    """Lemma L1: samples and deposit of a tile are bitwise independent of all but its nine tiles."""
    s = SheetLevel.from_ic(make_ic("stress"), 64, 4)
    k = int(np.nonzero((s.aI == 0) & (s.aJ == 7))[0][0])         # on the periodic seam
    z = s.sample(np.array([k]))
    keep = np.zeros(s.n_live, bool)
    keep[s.nbr[k].ravel()] = True
    D = s.D.copy()
    D[~keep] = np.nan
    assert np.array_equal(s.sample(np.array([k]), D=D), z)
    D[s.nbr[k][0, 0], :, 0, 0] += 1.0                            # farthest corner node of the ring: outside the stencil
    assert np.array_equal(s.sample(np.array([k]), D=D), z)
    D[s.nbr[k][0, 0], :, 7, 7] += 1.0                            # nearest one: inside
    assert not np.array_equal(s.sample(np.array([k]), D=D), z)


def test_kernels_match_frozen():
    rng = np.random.default_rng(0)
    ng, M = 32, 4000
    z = np.concatenate([rng.uniform(-1.5, 2.5, (M, 2)), rng.normal(size=(M, 2))], 1)      # unwrapped positions
    f = K.Field(ng)
    f.begin()
    K.deposit_particles(f.rho_pad, z, 1.0 / M)
    f.finish()
    pm = F.PMGrid(ng)
    acc = pm.new_density()
    F.deposit_pcs(acc, z[:, :2].copy(), 1.0 / M)
    rho = pm.finalize_density(acc)
    assert np.abs(f.rho - rho).max() < 1e-12
    phi = pm.potential(rho)
    assert np.abs(f.phi - phi).max() < 1e-14
    p = z[:, 2:].copy()
    F.kick_pcs(phi, z[:, :2].copy(), p, 0.37)
    z2 = z.copy()
    K.kick_particles(f.phi_pad, z2, 0.37)
    assert np.abs(z2[:, 2:] - p).max() < 1e-13
    a = np.empty((M, 2))
    K.gather_points(f.phi_pad, z, a)
    assert np.abs(z[:, 2:] + 0.37 * a - p).max() < 1e-13
    # the fused push equals kick, drift, deposit
    r1, r2 = np.zeros_like(f.rho_pad), np.zeros_like(f.rho_pad)
    z3 = z.copy()
    K.push_particles(f.phi_pad, r1, z3, 0.37, 0.05, 1.0 / M)
    z2[:, :2] += 0.05 * z2[:, 2:]
    K.deposit_particles(r2, z2, 1.0 / M)
    assert np.abs(z3 - z2).max() < 1e-14 and np.abs(r1 - r2).max() < 1e-15


def test_lean_nbody_matches_frozen_nbody():
    ic = make_ic("stress")
    a, b = LeanNBody(ic, 64, 32, offset=0.0), NBodyVP(ic, 64, 32)
    for _ in range(60):
        a.step(0.01)
        b.step(0.01)
    ca, cb = a.integrals(), b.conserved()
    assert np.abs(a.z[:, :2] - b.x).max() < 1e-13 and np.abs(a.z[:, 2:] - b.p).max() < 1e-13
    assert abs(ca["E"] - cb["E"]) < 1e-16 and abs(ca["K"] - cb["K"]) < 1e-16
