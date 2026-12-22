# STATUS (updated after each phase)

- [x] Orientation, baseline audit (`BASELINE.md`)
- [x] Lean control, local carrier, hybrid with ledger and transactions, causal policy (`src/maker`)
- [x] Tests: 43 passed (`python -m pytest -q -p no:cacheprovider tests`)
- [x] Exploration on the calibration IC; `EXPERIMENT_PLAN.md` frozen
- [x] H2 decisive runs (pre-registered): stress PASS at PM 256² and 512²; local FAIL on position accuracy (`results/SUMMARY.md`)
- [x] H1 mechanism experiments: exp03 (inherited error), exp04 (force ripple), exp05 (scoring audit), exp06 (bound), exp07 (sentinels)
- [ ] Post hoc policy v2 and second held-out IC
- [ ] Primary report
- [ ] Phase C packets, Phase D formal

Core source hash of the pre-registered campaign: `6fde105051a211c6`. Next command: see `reports/RESUME.md`, stage `v2_*`.
