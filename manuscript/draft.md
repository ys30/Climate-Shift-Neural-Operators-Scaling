# Beyond Model Scaling: Data Density, Training Budget, and Extreme-Event Fidelity of Neural Operators under Climate Shift

**Working manuscript v0.9 — results-backed draft, not submitted.** Reference metadata, visual figure inspection, full environment reconstruction, permanent archival deposition and journal formatting remain to be completed.

## Abstract

Neural operators are promising for data-driven prediction, but the consequences of scaling their capacity under climate distribution shift remain incompletely characterized. We investigate the interplay among model capacity, historical sampling density, and optimization budget using 87 primary Fourier neural operator fits across three CMIP6 climate models and 12 supplementary learning-rate fits in AWI. Models predict next-day simulated near-surface daily mean temperature from the actual previous-day field over the western United States. Increasing historical training density from 900 to 3,600 pairs at fixed optimizer updates reduced sparse future RMSE in 11 of 12 architecture–climate-model–scenario comparisons. Conversely, at the highest density, increasing model capacity from 1.05 to 4.22 million real scalar parameters increased contiguous-summer RMSE in all six climate-model–scenario cases and reduced extreme-event-day recall by 5.89–18.98 percentage points. Fixed-seed paired temporal block bootstrap intervals excluded zero in all six cases for each endpoint, whereas joint seed/block sensitivity intervals excluded zero in five RMSE and four recall cases. A supplementary AWI learning-rate experiment reversed the historical validation capacity ranking at the historically selected rate, yet retained the larger model's higher future summer RMSE and lower event recall in both scenarios; at the highest tested rate, recall rankings reversed. The results identify a protocol-dependent capacity–density–extreme-fidelity trade-off, motivating evaluation beyond aggregate historical prediction error.

## 1. Introduction

Neural operators (Li et al., 2021) approximate mappings between fields and have become an important approach to scientific machine learning. Their predictive utility under future climate conditions depends not only on interpolation within the historical training distribution but also on robustness to shifts in temperature statistics and extremes. Larger networks may fit more complex relationships, yet their relative benefits under restricted historical sampling and finite optimization budgets are not guaranteed.

This study addresses three questions: (i) how capacity affects future prediction skill relative to historical validation; (ii) whether increasing the diversity of sampled historical dates improves generalization under fixed update counts; and (iii) whether aggregate prediction skill adequately reflects upper-tail and contiguous extreme-event fidelity. We examine these questions in a matched three-GCM design and use the wider AWI architecture and loss-function experiments as complementary sensitivity analyses. We do not claim a universal scaling law or operational climate forecasting skill. Recent work on climate-invariant learning (Beucler et al., 2024), NeuralGCM (Kochkov et al., 2024), and future-temperature bias (Landsberg and Barnes, 2026) establishes that historical-to-future transfer is a known challenge. Global weather scaling experiments (Yu et al., 2026) further identify data-versus-capacity tradeoffs at fixed compute. Heatwave cold biases are also documented in operational AI weather models (Ennis et al., 2026). Our contribution is narrower: matched capacity-by-sampling-density contrasts in one-step simulated future temperature fields and contiguous hot-event fidelity, at fixed optimizer updates, with explicit initialization and temporal sensitivity. See [literature positioning](../docs/literature_positioning.md).

## 2. Methods

### 2.1 Data and temporal separation

Daily mean near-surface air temperature (tas, K) was obtained from CMIP6 (Eyring et al., 2016; O’Neill et al., 2016) for AWI-CM-1-1-MR, BCC-CSM2-MR and CAMS-CSM1-0, with one matched Historical/SSP245/SSP585 realization per model. The domain is bounded by 25–50 degrees N and 235–260 degrees E on the native grids (26 × 27 for AWI; 23 × 23 for BCC and CAMS). Each supervised pair comprises the actual previous-day field and the following day's target field. Native CF-calendar coordinates are checked before forming pairs; no interpolation between GCM grids is required. The nine model-experiment DOI citations are recorded in [the data citation registry](../docs/cmip6_data_citations.md); exact version-level identifiers require final verification.

Historical years 1980–2004 are used for training and 2005–2014 for checkpoint selection. The nested sampling designs D0, D1 and D2 contain 900, 1,800 and 3,600 training pairs, respectively, corresponding to 3, 6 and 12 source dates per calendar month per year. All densities retain the same 240 historical validation pairs, and D0 is contained in D1, which is contained in D2. The future sparse cohort comprises source dates 8 and 20 of each month in 2030, 2050 and 2080, producing 72 pairs per GCM and SSP. A separate continuous-summer cohort comprises target dates June 1–August 31 in each of those years (276 pairs per GCM and SSP). No future data are used to fit parameters, normalization statistics, thresholds or select checkpoints.

### 2.2 Model architecture and training

FNO models use spectral convolution with learned complex-valued coefficients, local pointwise transformations and lifting/projection layers. Real scalar parameter counts count both components of each complex parameter. The common architectures S1 and S2 have widths 32 and 64, eight retained modes in each spatial dimension and four blocks, yielding 1,054,017 and 4,215,425 real scalar parameters. The AWI capacity sensitivity additionally includes S0 (width 8, modes 4, depth 2), S3 (64, 12, 4) and S4 (64, 12, 6). Modes 12 are not supported on the 23 × 23 native grids by this implementation's nonoverlapping spectral bands.

Primary training uses Adam (learning rate 0.001), batch size 8 and three initialization seeds (11, 22, 33). Standardization uses only training target temperatures; each density has its own training-derived mean and standard deviation. Checkpoints minimize unweighted standardized historical validation MSE. The common fixed-update protocol uses 100 validation intervals of 113 optimizer updates, totaling 11,300 updates. Training streams shuffled batches continuously, so validation intervals need not correspond to complete dataset passes. D0 has a partial batch at each pass boundary; matched updates do not imply exactly equal sample exposures, FLOPs, memory, energy or runtime.

The AWI fixed-epoch sensitivity uses 100 full passes, allowing update counts to vary with density (11,300, 22,500 and 45,000 for D0/D1/D2). S4-D2 required segmented restart following execution timeouts; optimizer and RNG state were retained. A subsequent short same-runner restart regression matched the uninterrupted selected tensors and loss histories exactly; full 100-epoch equivalence remains unverified. A separate D0 AWI loss sensitivity compares standard MSE with fourfold squared-error weights on targets exceeding the local historical P95.

### 2.3 Evaluation metrics

Persistence predicts the next-day field using the actual previous-day field. RMSE, MAE and bias use cosine-latitude area weights across target fields. Positive bias denotes overprediction. Local hot-day classification uses strict exceedance of a grid-cell-specific calendar-month 95th percentile estimated from D0 training targets (75 per month); the reference is held fixed across densities and future scenarios. Recall and precision are calculated from area-weighted contingency counts.

A contiguous hot event comprises at least three consecutive target days exceeding the local monthly threshold at a grid cell. Event-day recall and precision measure overlap of days belonging to such events; they are not event-object matching metrics. Events never join different summers. Runs touching summer boundaries are flagged as censored and omitted from mean-duration and mean-intensity summaries, but their observed qualifying days remain in event-day metrics. All predictions are one-step forecasts with actual preceding-day simulated inputs, not autoregressive rollouts.

Upper-tail fidelity is assessed by differences between area-weighted predicted and target temperature quantiles. Conditional MSE contributions partition target cells into nonhot, 0–2 K, 2–4 K and >4 K exceedance bins. Contributions are normalized by total sample weight, so the bin contributions sum to total MSE. Spectral diagnostics use spatial demeaning, Hann windowing, orthonormal FFT and radial frequency-index bins; comparisons across grids require caution because index bins are not identical physical wavelengths.

### 2.4 Matched comparisons and uncertainty

The primary descriptive matched factorial contains 54 fits (three GCMs × two architectures × three densities × three seeds). Continuous-summer bootstrap evaluation uses 48 of these fits: all BCC/CAMS arms and AWI D1/D2 arms. Capacity contrasts compare S2 minus S1 at a fixed density. Density contrasts compare D2 minus D0 or D1 within architecture. The D2–D1 interaction is (S2-D2 minus S2-D1) minus (S1-D2 minus S1-D1).

For each GCM and SSP, 2,000 paired moving-block resamples are generated independently within each of the three summers, preserving complete spatial fields and identical sampled dates across models. Block lengths of 7 and 14 days are considered. Event masks are established on the original chronological sequences before resampling. Metrics are recomputed from daily sufficient statistics and contrasts averaged equally across seeds. Percentile intervals quantify temporal resampling uncertainty conditional on the fitted seeds and sampled summers. Paired seed resampling adds a sensitivity interval for initialization variability; with only three seeds it is not a precise estimate of a broad initialization population. Leave-one-seed-out and leave-one-summer-out analyses examine direction stability.

An exploratory family of 18 contrasts was defined after initial results: D2 capacity RMSE, D2 capacity event-day recall and D2–D1 recall interaction for six GCM–SSP cases. Approximate centered fixed-seed bootstrap p-values are adjusted by Holm separately for each block length. This is not a preregistered confirmatory test, nor does adjustment eliminate seed or climate-model uncertainty.

## 3. Results

### 3.1 Capacity and historical-to-future transfer

In the AWI D0 standard-loss experiment, expanding S0 (8,449 real scalar parameters) to S1 improved mean historical validation RMSE from 2.0343 to 1.9772 K. Sparse SSP245 and SSP585 RMSE decreased from 1.9323 to 1.8712 K and 1.8836 to 1.8104 K, respectively. Further capacity increases were nonmonotonic: S4 achieved historical RMSE 1.9770 K but future RMSE 1.9191 K (SSP245) and 1.9174 K (SSP585). Historical checkpoint-selection performance therefore did not reliably rank future prediction skill.

### 3.2 Training density and optimization budget

For AWI S1, increasing training density to D2 at fixed 11,300 updates reduced historical RMSE from 1.9772 to 1.8526 K and SSP585 sparse RMSE from 1.8104 to 1.6890 K. At 100 full epochs, S4-D2 yielded historical RMSE 1.8431 K versus 1.8531 K for S1-D2, yet SSP585 RMSE was 1.7857 versus 1.6979 K. The density benefit cannot be explained solely by extra optimizer updates, but the comparison does not establish equality of compute or convergence across architectures.

### 3.3 Cross-GCM sparse future prediction

D0-to-D2 density increases reduced sparse future RMSE in 11/12 matched comparisons and all six SSP585 comparisons. The exception was BCC S1 under SSP245 (+0.37% RMSE). At D2, S2 had higher sparse future RMSE in five of six GCM–scenario comparisons; BCC SSP245 was the exception. These exceptions demonstrate dependence on target cohort and climate model.

### 3.4 Continuous-summer capacity effects

At D2 and 11,300 updates, S2 minus S1 yielded positive mean summer RMSE differences and negative mean event-day recall differences in all six cases:

| GCM | SSP | RMSE difference (K) | Event-day recall difference (percentage points) |
|---|---|---:|---:|
| AWI | 245 | 0.0731 | -14.51 |
| AWI | 585 | 0.1556 | -10.73 |
| BCC | 245 | 0.0357 | -18.98 |
| BCC | 585 | 0.1391 | -16.20 |
| CAMS | 245 | 0.0275 | -5.89 |
| CAMS | 585 | 0.0515 | -6.74 |

In AWI SSP585, D2 event-day recall decreased from 78.62% (S1) to 67.89% (S2) to 52.94% (S4), while precision increased from 89.92% to 92.72% to 94.40%. Mean uncensored duration was 8.99, 8.38 and 6.86 days against a target mean of 9.31 days. Mean duration errors are not universally worse for larger models: BCC SSP585 and CAMS SSP245 provide counterexamples. Event-day overlap and duration fidelity therefore require separate reporting.

### 3.5 Upper-tail fidelity and conditional error

At AWI D2 under sparse SSP585 evaluation, S4 minus S1 added approximately 0.530 K squared MSE. Hot target cells represented 28.2% of area-weighted samples and accounted for 71.1% of additional MSE. S4 systematically underestimated temperatures in hot bins, with the greatest absolute conditional cold bias in the >4 K bin. Near-threshold hot cells exhibited the largest recall deficit. These are complementary error diagnostics, not proof of a causal mechanism.

Under continuous-summer SSP585 evaluation, BCC P99 bias changed from -1.350 K (S1-D2) to -2.402 K (S2-D2), and CAMS from -0.627 to -1.055 K. The SSP245 direction was consistent. Quantile bias measures distributional fidelity rather than the conditional error at a particular extreme cell. Spatial spectral errors do not provide a sufficient explanation of the upper-tail deficit.

### 3.6 Statistical robustness and interaction

Fixed-seed 7- and 14-day block intervals excluded zero for all six D2 capacity RMSE contrasts, six capacity recall contrasts and six D2–D1 recall interactions. The exploratory Holm-adjusted approximate p-values were below 0.05 for all 18 contrasts at either block length. Joint seed/block sensitivity intervals excluded zero in five of six capacity RMSE, four of six capacity recall, and four of six recall interaction cases. CAMS recall contrasts were sensitive to initialization; BCC SSP245 RMSE also crossed zero. All 36 leave-one-seed-out and 36 leave-one-summer-out capacity contrasts preserved the original sign.

D2–D1 recall interactions were consistently negative: -17.51/-10.17 (AWI), -9.67/-8.29 (BCC), and -13.04/-10.46 (CAMS) for SSP245/585, respectively. The range was -17.51 to -8.29 percentage points. This direction consistency is descriptive and the joint intervals qualify its robustness.

### 3.7 Independent near-present SSP reference and baseline skill

The 2015–2024 SSP reference evaluation uses 240 previously unused pairs per GCM/scenario, compared with 72 sparse future pairs, without changing any checkpoint. It is a simulated near-present reference, not an observational or CMIP6 Historical test. Monthly local climatology and monthly local linear anomaly regression are fitted exclusively to D0 historical pairs. All 36 configuration-level means (three GCMs, two scenarios, six configurations) outperform persistence, climatology and D0 linear anomaly regression in both periods. Density-matched climatology and linear anomaly baselines were subsequently fitted using the D0, D1 and D2 historical cohorts. Across both periods, 72 of 72 configuration-period means outperform all three matched baselines (including persistence).

At D2, the larger S2 model has higher mean RMSE than S1 in all six reference comparisons. The future-minus-reference change in the capacity contrast is:

| GCM | SSP | Reference S2-S1 (K) | Future S2-S1 (K) | Difference (K) |
|---|---|---:|---:|---:|
| AWI | 245 | 0.01834 | 0.00575 | -0.01259 |
| AWI | 585 | 0.02084 | 0.03212 | 0.01128 |
| BCC | 245 | 0.04613 | -0.02091 | -0.06704 |
| BCC | 585 | 0.02255 | 0.07367 | 0.05112 |
| CAMS | 245 | 0.00369 | 0.01286 | 0.00917 |
| CAMS | 585 | 0.00444 | 0.03937 | 0.03493 |

Under SSP585, the additional loss of S2 relative to S1 is positive in all three GCMs, also in persistence-normalized RMSE skill (additional relative skill loss approximately 0.65, 1.88 and 1.41 percentage points in AWI, BCC and CAMS respectively). SSP245 shows mixed signs. These results demonstrate that capacity disadvantage is not unique to future climate conditions. They suggest possible amplification under SSP585 but do not identify a causal forcing effect, because sampled years, weather variability and baseline difficulty differ. A subsequent exploratory 4,000-replicate paired bootstrap resamples months within each year, retaining both scheduled dates and full spatial fields, with independent draws between reference and future periods. Whole-year resampling and joint paired seed resampling provide sensitivity analyses. All six D2 RMSE amplification joint month/seed intervals include zero; BCC SSP245 (negative) and CAMS SSP585 (positive) exclude zero under joint whole-year/seed resampling. Consequently, SSP585 amplification is a suggestive descriptive pattern, not a robustly established shift-specific effect.

### 3.8 Density-matched baselines and reference-shift uncertainty

For SSP585 future D2, linear anomaly RMSE is 2.0650, 2.5893 and 2.3515 K for AWI, BCC and CAMS, respectively. S1 achieves 1.6890, 2.3368 and 1.9093 K (18.21%, 9.75%, and 18.80% lower). These comparisons hold training sample density fixed, but do not establish superiority over other neural architectures.

| GCM | SSP | D2 RMSE amplification (K) | Joint month/seed 95% sensitivity interval |
|---|---|---:|---|
| AWI | 245 | -0.01259 | [-0.05810, 0.03162] |
| AWI | 585 | 0.01128 | [-0.05400, 0.07170] |
| BCC | 245 | -0.06704 | [-0.16571, 0.01927] |
| BCC | 585 | 0.05112 | [-0.01570, 0.12358] |
| CAMS | 245 | 0.00917 | [-0.04332, 0.06369] |
| CAMS | 585 | 0.03493 | [-0.00893, 0.08128] |

Joint month/seed intervals for persistence-normalized amplification likewise all include zero. The whole-year sensitivity differs for BCC SSP245 (negative RMSE interval) and CAMS SSP585 (positive RMSE interval). Given only three future years and three seeds, neither establishes a population-level or causal forcing effect. This supplementary exploratory analysis qualifies rather than overturns the matched contiguous-summer capacity findings.

### 3.9 Training dynamics and resource sensitivity

A historical-only audit of all 54 common-factorial fits verified 100 finite training/validation records per fit, the minimum validation checkpoint index, and 54 distinct checkpoint hashes. No fitted model selected its optimum in intervals 81–100. S2 selected an earlier mean best interval than S1 in all nine GCM–density cells. At D2, mean best intervals were 57.3 versus 32.3 (AWI), 37.3 versus 27.0 (BCC), and 48.3 versus 27.0 (CAMS), for S1 and S2 respectively. All six D2 configuration means showed declining training loss but increasing validation MSE when comparing intervals 81–100 with 61–80. This pattern is consistent with overfitting under the existing protocol and does not support a simple explanation based solely on too few optimizer updates. It does not demonstrate optimal convergence, rule out learning-rate sensitivity, or establish overfitting as the causal explanation for capacity effects.

At D2, mean S2/S1 elapsed-time ratios were 5.11, 4.06 and 4.38 for AWI, BCC and CAMS respectively; peak process RSS increased approximately 20%. These measurements are observed CPU runner costs, not controlled hardware benchmarks or equal-FLOP comparisons. See supplementary training curves and the machine-readable convergence summary.

### 3.10 Event-duration and target-distribution sensitivity

Re-evaluating 48 frozen models with minimum event durations of three and five consecutive days reproduces the original three-day scores. At D2 the five-day S2-minus-S1 recall contrasts are -16.19/-11.76 (AWI), -22.43/-19.17 (BCC), and -6.27/-7.86 (CAMS) percentage points for SSP245/585 respectively. All six mean contrasts become more negative, with an equal-case average of approximately -13.95 pp compared with -12.18 pp for three-day events. These are descriptive sensitivity results, without new paired uncertainty intervals.

For SSP585, area-weighted target mean temperature in the sampled 2080 summer exceeds that in 2030 by 4.07, 4.03 and 2.26 K (AWI, BCC and CAMS). The corresponding P99 differences are 3.06, 5.76 and 1.84 K. Historical local monthly P95 exceedance fractions increase from 17.62% to 67.42%, 24.53% to 62.86%, and 10.81% to 35.63%, respectively. The distribution changes are not identical mean shifts across GCMs. These comparisons concern sampled simulated summers, not long-term climate trends; pooled spatial-temporal variance is not temporal weather variance. The matched near-present target distribution remains a separate diagnostic.

### 3.11 Learning-rate sensitivity

Twelve additional AWI D2 fits vary Adam learning rate (0.0003 and 0.003) for S1 and S2 with three paired seeds, unchanged historical data and 11,300 optimizer updates. Together with six frozen 0.001 controls, all 18 fits were independently replayed on historical validation, sparse future and contiguous summer cohorts. Selection among the three rates uses only mean historical validation RMSE across seeds, before opening SSP data. Both architectures select 0.0003. This is selection on the same historical validation set, not independent historical testing.

| Rate | Historical RMSE S1/S2 (K) | SSP245 summer RMSE S1/S2 (K) | SSP585 summer RMSE S1/S2 (K) |
|---|---|---|---|
| 0.0003 | 1.8462 / 1.8301 | 1.3839 / 1.4317 | 1.3695 / 1.5199 |
| 0.001 | 1.8526 / 1.8837 | 1.4188 / 1.4919 | 1.4208 / 1.5765 |
| 0.003 | 1.8838 / 1.9039 | 1.5094 / 1.5190 | 1.5424 / 1.5381 |

At the historically selected rate, S2 improves historical validation RMSE relative to S1 by 0.88%, but has higher future sparse RMSE by 0.29% and 1.15% and higher summer RMSE by 3.46% and 10.99% (SSP245 and SSP585). Three-day event-day recall differences (S2 minus S1) are -16.71 and -11.85 pp; five-day differences are -19.77 and -13.31 pp. At 0.003, three-day recall reverses direction in both scenarios and summer RMSE reverses in SSP585, while absolute summer RMSE is worse for both architectures than at 0.0003. Thus the capacity contrast is sensitive to optimization but persists under the historically selected rate in AWI. All comparisons are descriptive and limited to one GCM, three rates, three seeds and a fixed step budget; the lower rate's S1 best checkpoints occur late (92, 98, 98), so longer training could alter results. Historical validation and future summer cohorts differ in seasonal composition and sample schedule, preventing causal attribution to climate shift.

## 4. Discussion

The observed data-density advantage is consistent with, but does not reproduce, compute-optimal global weather scaling results (Yu et al., 2026). Existing evidence for cold-biased AI climate forecasts and heatwave temperature errors motivates the tail diagnostics; their existence alone is not a novel finding. Our factorial design instead quantifies how such errors change with capacity and sampling density. Effective-resolution studies (Selz et al., 2026) motivate spectral analysis, but our diagnostics do not establish smoothing as a causal mechanism.

The independent near-present reference establishes that the larger-model disadvantage predates the future evaluation; a climate-specific amplification claim must therefore be separated from ordinary generalization and optimization limitations. The study distinguishes capacity scaling from sampling density and optimization-step budgets. The three-GCM pattern suggests that a larger FNO trained under a fixed update count need not improve future temperature prediction, even when historical training data are increased. The AWI learning-rate sensitivity confirms that optimization affects capacity rankings: the historically selected rate reverses the historical validation ranking but not the future summer ranking, while high-rate event recall reversals limit the generality of the original result. The comparison does not isolate representational effects from convergence, regularization or optimizer behavior. Equal steps are not equal compute. The upper-tail and event-day diagnostics show that average error alone can conceal practically relevant changes in hot-event prediction. The evidence supports reporting multiple complementary fidelity metrics rather than selecting an architecture exclusively by historical MSE.

Limitations include one realization per GCM, three sampled future summers, three seeds, native-grid differences, daily mean rather than maximum temperature, and a one-step supervised simulated target. Temporal bootstrap intervals do not capture uncertainty from the choice of climate models, years or forcing scenarios. The three-day local-P95 event is a research definition, not a universal heatwave or health-risk definition. Additional GCMs, ensembles, independent years, autoregressive evaluations, architecture-specific optimization and comparison against other operator families are future work. Learning-rate sensitivity has been examined only in AWI and does not establish architecture-specific optimality across GCMs.

## 5. Conclusions

Within this controlled benchmark, expanding historical sampling density generally improves future RMSE, whereas capacity increases at fixed optimizer updates can reduce temperature and extreme-event fidelity. These patterns are replicated across three GCMs under the primary protocol but exhibit initialization, cohort and learning-rate dependence. The AWI historically selected learning-rate comparison retains the future summer fidelity disadvantage despite reversing the historical validation ranking. Robust climate-shift evaluation should explicitly account for training density, model capacity, update budget and extreme-event metrics.

## Data and code availability

Code and experiment registry: https://github.com/ys30/Climate-Shift-Neural-Operators-Scaling . See docs/experiment_registry.md for actual run IDs and artifacts. A publication archive audit recovered 140 source artifacts (282 files, 1,793,516,445 uncompressed bytes), verified all 99 distinct formal checkpoint SHA-256 hashes against their fit summaries, and tested the integrity of the generated fit, data and evaluation ZIP archives. File-level and bundle-level checksum manifests are provided. The verified bundle is available at https://github.com/ys30/Climate-Shift-Neural-Operators-Scaling/actions/runs/47594961629/artifacts/15964344554 ; this GitHub artifact is time-limited. Permanent deposition and DOI remain pending. No journal submission has been made.

### Restart regression

A separate historical-only S4-D2 regression compared four uninterrupted epochs with two plus two resumed epochs using seed 11, the actual AWI training cohort, and the production segmented implementation with test-only shortened epoch guards. On a single CPU runner (PyTorch 2.15.0+cpu, NumPy 2.4.6), both selected epoch 3, with identical best-checkpoint tensors and training/validation histories (maximum absolute differences 0.0), and historical RMSE 2.010189493575901 K. This validates the short restart regression, not a full 100-epoch replay or cross-hardware bitwise reproducibility. See experiments/publication_reproducibility_audit.json. Representative original training and evaluation installation versions have since been reconstructed from original job logs (docs/training_environment.md; experiments/evaluation_environment_evidence.json; environments/). These are not complete original environment locks or independently tested fresh installations.

## Figure inventory (v0.9)

Figures 1–5 and S1: generated by scripts/plot_manuscript_figures.py. Figure 6: scripts/collect_core_robustness.py. Full bundle: https://github.com/ys30/Climate-Shift-Neural-Operators-Scaling/actions/runs/47557269732/artifacts/15948815870 . Supplementary Figure S2 and training audit: https://github.com/ys30/Climate-Shift-Neural-Operators-Scaling/actions/runs/47570542335/artifacts/15953627173 . Figure generation succeeded; independent visual inspection and durable archive remain pending.

Figure 7: scripts/plot_learning_rate.py, [successful figure bundle](https://github.com/ys30/Climate-Shift-Neural-Operators-Scaling/actions/runs/47592174749/artifacts/15963048291). Panels a–c show historical validation and future summer RMSE, d–e show three- and five-day event recall, and f shows relative S2-minus-S1 RMSE at the historically selected learning rate. All rates and reversals are retained. Curves show three-seed means, not uncertainty intervals.

## References (working bibliography)

See [references_verified.bib](references_verified.bib) for nine scholarly records and [CMIP6 data citation registry](../docs/cmip6_data_citations.md) for nine experiment-level data citations. Author-year citations are matched to these records; final publisher metadata and dataset-version checks remain required before typesetting.

## Supplementary information

[Supplementary Materials](supplementary_materials.md) contains the detailed experiment inventory, methods, statistical sensitivity, environment evidence and archive links.
