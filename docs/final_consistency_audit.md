# Final consistency audit — manuscript v0.9

Scope: targeted source-summary-to-text checks, not a complete independent raw-data-to-paper replay.

| Check | Evidence | Finding |
|---|---|---|
| D2 3/5-day recall | experiments/duration_sensitivity_summary.json | All six signs preserved; exact six-case means -12.1755746893 and -13.9477542033 pp; round to -12.18/-13.95. |
| Whole-year amplification | experiments/reference_shift_summary.json | Joint year/seed intervals exclude zero for BCC SSP245 (negative) and CAMS SSP585 (positive), correcting section 3.7; all six joint month/seed intervals include zero. |
| LR historical | experiments/awi_lr_historical_summary.json | Means at .0003 S1 1.8462308345, S2 1.8300849119; at .003 S1 1.8837584418, S2 1.9039487881; printed table matches four-decimal rounding. |
| Conditional hot MSE | experiments/summer_diagnostics_summary.json, run 47156580608 | S4-S1 total approximately .529745 K²; hot contribution approximately .376738 K² or 71.1%; hot area-time fraction .282010. Largest hot recall deficit in 0–2 K bin (~14.47 pp). |
| Restart language | experiments/publication_reproducibility_audit.json | Short 4 vs 2+2 regression passed; full 100-epoch equivalence remains unverified. |
| Environment | docs/training_environment.md and experiments/evaluation_environment_evidence.json | Representative log-derived versions documented; fresh install and complete environment lock not established. |

Open: full bibliography metadata and text citation matching (including data version/realization PIDs), complete independent source-to-table replay, figure visual inspection, permanent deposition. No v1.0 release or journal submission claimed.
