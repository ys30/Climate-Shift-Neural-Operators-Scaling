# Literature positioning audit — 2026-12-05

Targeted search, not a systematic review. Sources verified against publisher/official proceedings landing pages. No priority claim is justified by absence from this search.

| Work | Established finding / scope | Distinction from this project |
|---|---|---|
| Climate-invariant machine learning (2024), https://pmc.ncbi.nlm.nih.gov/articles/PMC10849594/ | Climate-invariant representations improve transfer in changed climates. | We test capacity/density effects, not invariant representation learning. |
| Neural general circulation models for weather and climate (2024), https://doi.org/10.1038/s41586-024-07744-y | Hybrid weather/climate prediction, limits in extrapolation to substantially changed climates. | Regional one-step simulated tas, not a full GCM. |
| Fourier Neural Operators for Arbitrary Resolution Climate Data Downscaling (2024), https://www.jmlr.org/papers/v25/23-0597.html | FNO downscaling and resolution transfer. | Temporal climate shift rather than resolution transfer. |
| Can AI weather models predict out-of-distribution gray swan tropical cyclones? (2025), https://doi.org/10.1073/pnas.2420914122 | OOD extreme cyclone evaluation. | Local temperature exceedance runs and controlled capacity/density contrasts. |
| A foundation model for the Earth system (2025), https://doi.org/10.1038/s41586-025-09005-y | Joint model/data scaling and improved fine-tuning across tasks. | Small controlled regional benchmark, not a foundation model. |
| Forecasting the Future With Yesterday's Climate: Temperature Bias in AI Weather and Climate Models (2026), https://doi.org/10.1029/2025GL119740 | Historical-training-associated cold biases in future climates. | Cold bias itself is not novel; quantify its relation to FNO capacity and density. |
| Scaling Laws of Global Weather Models (Yu et al., ICML 2026), https://proceedings.mlr.press/v306/yu26r.html | Empirical weather scaling and compute-optimal tradeoffs favor more training data. | We hold optimizer updates, not FLOPs, fixed; assess future SSP transfer and contiguous hot-event recall interactions. |
| Turning up the Heat (2026), https://doi.org/10.1002/met.70249 | Heatwave temperature cold biases in GraphCast, Pangu and GenCast. | Matched within-family capacity interventions rather than operational model comparison. |
| On the Effective Resolution of AI Weather Prediction Models (2026), https://journals.ametsoc.org/view/journals/aies/5/4/AIES-D-25-0121.1.xml | Deterministic prediction smoothing and effective resolution. | Spectral diagnostics are descriptive; no causal attribution of tail bias to smoothing. |
| CERA (2026), https://doi.org/10.1029/2025MS005431 | Learned climate-invariant representations for changed-climate parameterization. | Different task and mitigation objective. |

## Revised contribution
The strongest candidate contribution is the matched capacity-by-historical-sampling-density interaction in contiguous hot-event fidelity under simulated future climate shift, with fixed optimizer updates, three GCMs, and paired temporal and seed sensitivity analyses. Six mean D2-D1 recall interactions are negative; four of six joint seed/block sensitivity intervals exclude zero. Do not claim universal scaling, causal mechanisms, compute-optimal scaling, or first discovery of cold bias. 

## Reviewer risks
1. Same updates are not equal compute or equal convergence. Report measured cost and acknowledge architecture-dependent optimization.
2. Historical validation is not an independent historical test. A historical holdout would strengthen identification of shift-specific degradation.
3. Persistence and simple climatology/anomaly regression should contextualize predictive skill. FNO-only comparisons cannot establish superiority to other model families.
4. Only three summers, GCMs, and seeds; conditional inference and exploratory Holm correction are not population-level confirmation.
5. Data density means sampled dates, not independent samples or spatial resolution. One-step teacher-forced simulated tas is not operational weather or climate projection.

## Next evidence priorities
Verify source bibliographic metadata, expand searches for operator scaling and climate-shift benchmarks, audit baseline skill, and consider a separately labeled historical holdout and architecture-specific optimization sensitivity. Keep original 87-fit inventory frozen.
