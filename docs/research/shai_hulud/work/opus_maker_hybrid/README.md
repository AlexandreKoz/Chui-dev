# The Maker hybrid (SHAI-HULUD mission 04)

A causal one-way hybrid for the 2D periodic Vlasov–Poisson problem: a cold phase sheet that hands matter over to N-body particles before it stops being
representable. Research code, isolated from production CHUI; it reads `../fable_adaptive_vp` and never modifies it.

**Result**: the hybrid works and its release is exact, but it matches N-body accuracy at a saving (26% time) on one of three initial conditions only. Start with
[`reports/FINAL_REPORT.md`](reports/FINAL_REPORT.md).

Smoke test (all tests plus two end-to-end runs; environment in [`reports/RESUME.md`](reports/RESUME.md)):

```bash
python experiments/smoke.py
```

| Path | Content |
|---|---|
| `src/maker/` | N-body control, sheet carrier, hybrid, policy, bound, packets |
| `tests/` | 54 regression and adversarial tests |
| `experiments/` | resumable drivers `exp01`–`exp10`, gate evaluation `analyze.py`, frozen `plan.json` |
| `research/` | mathematics, proof ledger, packet study |
| `formal/` | Lean plan (not compiled) |
| `results/` | compact JSON, `SUMMARY.md`, `test_output.txt` |
| `reports/` | baseline audit, registered plan with addendum, status, resume, final report |
