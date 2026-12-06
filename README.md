# Climate-Shift Neural Operators — Scaling

Research on how Fourier neural operator (FNO) capacity, historical sampling density and optimization budget affect daily temperature prediction under simulated future climate shifts.

**Status:** main experiments frozen; manuscript and reproducibility materials in preparation. This is an independent extension of [Climate-Shift-Neural-Operators](https://github.com/ys30/Climate-Shift-Neural-Operators), not a claim of operational weather forecasting.

## Experiment inventory
- 99 formal fitted models: 87 primary fits plus 12 supplementary AWI learning-rate fits, all evaluated on sparse future SSP cohorts.
- Three CMIP6 GCMs: AWI-CM-1-1-MR, BCC-CSM2-MR, CAMS-CSM1-0; one realization per GCM.
- 54-model common architecture/density/step-budget factorial: S1/S2 × D0/D1/D2 × 3 seeds × 3 GCMs.
- 54 fitted models evaluated on continuous summer sequences; this inventory differs from the 54-model factorial (AWI includes S4 and lacks D0 summer arms).
- 48 models in matched S1/S2 summer bootstrap analyses.
- Training 1980–2004; checkpoint selection 2005–2014; SSP245/585 evaluation in 2030, 2050, 2080. Daily mean near-surface air temperature (tas), Western US 25–50°N, 235–260°E, native grids.
- D0/D1/D2: 900/1800/3600 nested historical pairs; identical 240 validation pairs within each GCM.
- Historical-only normalizers and local monthly P95 reference; no SSP fitting or checkpoint selection.

## Selected results
Under the primary Adam learning-rate protocol (0.001), at fixed 11,300 optimizer updates, increasing D0 to D2 improves sparse future RMSE in 11 of 12 GCM/scenario/architecture comparisons. At D2, increasing capacity from S1 (1,054,017 real scalar parameters) to S2 (4,215,425) increases contiguous-summer RMSE in all six GCM/scenario comparisons, and reduces event-day recall by 5.89–18.98 percentage points.

| GCM | SSP | S2 minus S1 summer RMSE (K) | S2 minus S1 event-day recall (pp) |
|---|---|---:|---:|
| AWI | 245 | +0.0731 | -14.51 |
| AWI | 585 | +0.1556 | -10.73 |
| BCC | 245 | +0.0357 | -18.98 |
| BCC | 585 | +0.1391 | -16.20 |
| CAMS | 245 | +0.0275 | -5.89 |
| CAMS | 585 | +0.0515 | -6.74 |

The fixed-seed paired temporal block intervals exclude zero for all six comparisons per metric. Joint seed/block sensitivity intervals exclude zero for five of six RMSE effects and four of six recall effects. All 18 exploratory core contrasts pass Holm adjustment of approximate centered fixed-seed block-bootstrap p-values at both 7- and 14-day block lengths. These are conditional analyses, not population-level inference across climate models or random initializations.

### Supplementary sensitivity results

- All 72 configuration-period means outperform persistence and density-matched monthly climatology and linear anomaly regression.
- Five-day event definitions preserve all six D2 recall disadvantage directions (5-day S2-minus-S1 differences: -6.27 to -22.43 percentage points).
- All 54 audited primary factorial fits select best checkpoints before interval 81; this does not establish optimal convergence.
- In AWI, historical validation selects Adam learning rate 0.0003 for both architectures among three tested rates. S2 has 0.88% lower historical validation RMSE but 3.46%/10.99% higher future summer RMSE and 16.71/11.85 pp lower three-day recall (SSP245/585). At 0.003, recall rankings reverse in both scenarios. These are descriptive, one-GCM optimization sensitivities.
- Reference-to-future capacity amplification under SSP585 is directionally consistent but all six D2 joint month/seed RMSE intervals include zero; no robust causal forcing effect is established.

## Figures and results

[Main figures 1–6 and S1](https://github.com/ys30/Climate-Shift-Neural-Operators-Scaling/actions/runs/47557269732/artifacts/15948815870) · [Training audit / S2](https://github.com/ys30/Climate-Shift-Neural-Operators-Scaling/actions/runs/47570542335/artifacts/15953627173) · [Learning-rate figure 7](https://github.com/ys30/Climate-Shift-Neural-Operators-Scaling/actions/runs/47592174749/artifacts/15963048291). Machine-readable configuration summaries are in experiments/. Figure generation succeeded; visual inspection and durable archive remain pending.

## Reproducibility
See [experiment registry](docs/experiment_registry.md) and [manuscript draft](manuscript/draft.md). GitHub Actions artifacts contain hash-checked source cohorts, fitted checkpoints and JSON metrics; artifact retention is finite. The registry links to the actual runs. Workflows use CPU PyTorch. Fixed optimizer updates are not equal FLOPs, wall time or energy. Future sequences use actual previous-day simulated tas as input, not autoregressive forecasts.

## Scope and limitations
These are simulated CMIP6 daily-mean temperature targets, not observed future weather or daily maximum temperature. Sparse annual cohorts do not measure continuous heat events. The continuous summer endpoint identifies grid-cell days belonging to at least three consecutive days above a historical local monthly P95. Only three future summers, three training seeds and three GCM realizations are studied. Capacity effects depend on architecture, training density, optimization and metric; no universal scaling law or causal mechanism is established.
