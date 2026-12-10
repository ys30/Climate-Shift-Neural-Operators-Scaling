# Beyond Prediction Error: Capacity, Training Protocols, and Extreme-Event Fidelity of Neural Operators under Climate Shift


## Abstract

We examine how historical sampling density, model capacity, and training protocols affect next-day simulated temperature prediction and contiguous hot-event fidelity. The benchmark comprises 165 formal fits, including 159 Fourier neural operators (FNOs) and six parameter-matched convolutional neural networks (CNNs), using three CMIP6 climate models. Increasing historical sampling from 900 to 3,600 pairs at fixed optimizer updates improved sparse future RMSE in 11 of 12 matched comparisons. In the extended evaluation of eight sampled summers (2020–2090), five-seed mean RMSE was higher for the larger FNO in all six climate-model–scenario cases. Three-day event-day recall decreased by an equal-case mean of 7.08 percentage points using historical local P95 thresholds and 9.35 points using retrospective future-relative thresholds. Joint seed and 14-day block sensitivity intervals excluded zero in four RMSE, three historical-threshold recall, and four relative-threshold recall comparisons. Persistence retained higher mean recall than both FNO capacities across all six cases despite generally higher RMSE. Historical-only optimizer selection did not remove the mean capacity disadvantage, but its magnitude changed across climate models. In AWI, longer training narrowed the recall gap and matched CNNs exhibited smaller capacity-related recall deficits. Land-only evaluation preserved the mean effect directions in all three climate models. These findings support multi-metric evaluation and protocol-sensitive capacity comparisons rather than a universal scaling law or causal climate-shift amplification claim.

## 1. Introduction

Neural operators (Li et al., 2021) approximate mappings between fields and have become an important approach to scientific machine learning. Their predictive utility under future climate conditions depends not only on interpolation within the historical training distribution but also on robustness to shifts in temperature statistics and extremes. Larger networks may fit more complex relationships, yet their relative benefits under restricted historical sampling and finite optimization budgets are not guaranteed.

This study addresses three questions: (i) how capacity affects future prediction skill relative to historical validation; (ii) whether increasing the diversity of sampled historical dates improves generalization under fixed update counts; and (iii) whether aggregate prediction skill adequately reflects upper-tail and contiguous extreme-event fidelity. We examine these questions in a matched three-GCM design and use the wider AWI architecture and loss-function experiments as complementary sensitivity analyses. We do not claim a universal scaling law or operational climate forecasting skill. Recent work on climate-invariant learning (Beucler et al., 2024), NeuralGCM (Kochkov et al., 2024), and future-temperature bias (Landsberg and Barnes, 2026) establishes that historical-to-future transfer is a known challenge. Global weather scaling experiments (Yu et al., 2026) further identify data-versus-capacity tradeoffs at fixed compute. Heatwave cold biases are also documented in operational AI weather models (Ennis et al., 2026). Our contribution is narrower: matched capacity-by-sampling-density contrasts in one-step simulated future temperature fields and contiguous hot-event fidelity, at fixed optimizer updates, with explicit initialization and temporal sensitivity. 

## 2. Methods

### 2.1 Data and temporal separation

Daily mean near-surface air temperature (tas, K) was obtained from CMIP6 (Eyring et al., 2016; O’Neill et al., 2016) for AWI-CM-1-1-MR, BCC-CSM2-MR and CAMS-CSM1-0, with one matched Historical/SSP245/SSP585 realization per model. The domain is bounded by 25–50 degrees N and 235–260 degrees E on the native grids (26 × 27 for AWI; 23 × 23 for BCC and CAMS). Each supervised pair comprises the actual previous-day field and the following day's target field. Native CF-calendar coordinates are checked before forming pairs; no interpolation between GCM grids is required. The nine model-experiment DOI citations are recorded in [the data citation registry](../docs/cmip6_data_citations.md); exact version-level identifiers require final verification.

Historical years 1980–2004 are used for training and 2005–2014 for checkpoint selection. The nested sampling designs D0, D1 and D2 contain 900, 1,800 and 3,600 training pairs, respectively, corresponding to 3, 6 and 12 source dates per calendar month per year. All densities retain the same 240 historical validation pairs, and D0 is contained in D1, which is contained in D2. The future sparse cohort comprises source dates 8 and 20 of each month in 2030, 2050 and 2080, producing 72 pairs per GCM and SSP. A separate continuous-summer cohort comprises target dates June 1–August 31 in each of those years (276 pairs per GCM and SSP). No future data are used to fit model parameters or normalization statistics or select checkpoints; the historical threshold is training-only, while the retrospective relative threshold is defined solely for evaluation.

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

Earlier exploratory Holm-adjusted fixed-seed tests are retained in the supplement; they are not confirmatory.

### 2.5 Revision extensions and primary inference

The original 99 fits were retained unchanged. The revision added 12 D2 FNO fits (seeds 44 and 55), 36 cross-GCM optimizer candidates, 12 AWI exposure controls, and six AWI CNN fits, yielding 165 distinct formal fits. The extended primary D2 comparison uses 30 FNO checkpoints (three GCMs, two capacities, five seeds) on June–August target dates in 2020, 2030, 2040, 2050, 2060, 2070, 2080 and 2090 (736 pairs per GCM/scenario). AWI and BCC additionally cover 2100; CAMS source stores end in 2099, so 2100 is excluded from the common cohort. No dates are imputed. All models predict from the actual preceding simulated field.

The historical local P95 is fixed from D0 training targets. A separate retrospective relative P95 is estimated per cell and calendar month from the pooled eight future summers, using the same threshold for all predictions and baselines. It is a diagnostic target-distribution reference, not an operational forecast threshold or a fitted-model input. Three- and five-day runs are defined within uninterrupted summers. Persistence and density-matched linear anomaly predictions are evaluated alongside the FNOs.

Primary uncertainty uses 4,000 paired moving-block draws (7 and 14 days) within each of eight summers, with identical resampled daily fields across arms and paired seed resampling. Event membership is computed before resampling. Differences are equal-seed means of per-seed RMSE or weighted recall differences. Joint seed/block intervals are sensitivity intervals conditional on the selected realizations, years and fitted seeds; the retrospective threshold itself is held fixed. The earlier three-seed analyses and post hoc multiplicity-adjusted tests are supplementary.

For BCC/CAMS D2, historical-only protocol selection compares constant Adam rates 0.0003, 0.001 and 0.003 and AdamW with cosine decay from 0.001 to 0.00001 and weight decay 0.0001. Three-seed mean standardized historical validation MSE selects a protocol separately per architecture and GCM, before SSP evaluation; AWI uses its earlier three-rate grid. These are limited searches, not independent historical testing. AWI Pseudo-D2 repeats each of 900 D0 pairs four times, using 11,300 updates; D2-long uses 45,000 updates with 3,600 unique pairs. The latter validates every 450 updates instead of 113, so checkpoint-selection frequency also differs. The eight-layer residual spatial CNN uses 3x3 convolutions, GELU and identical coordinate input channels, with 1,052,881 or 4,208,161 real parameters, three seeds and the original 11,300-update Adam protocol. Parameter matching does not match FLOPs, receptive fields or optimal training.

Spatial sensitivity retains the frozen checkpoints and changes evaluation weights to cosine latitude times either an indicator of land fraction at least 50% or fractional land cover. AWI uses native historical sftlf; CAMS uses native 1pctCO2 fixed-field sftlf from the same realization and exactly matching coordinates. BCC uses native hist-resIPO fixed-field sftlf (r1i1p1f1, gn, v20190613), obtained from ESGF and verified against the complete historical temperature grid. All three masks match the respective temperature realization and native coordinates exactly; no regridding is used. The BCC and CAMS masks come from different experiments than the historical temperature data.

## 3. Results

### 3.1 Training density and optimization budget

For AWI S1, increasing training density to D2 at fixed 11,300 updates reduced historical RMSE from 1.9772 to 1.8526 K and SSP585 sparse RMSE from 1.8104 to 1.6890 K. At 100 full epochs, S4-D2 yielded historical RMSE 1.8431 K versus 1.8531 K for S1-D2, yet SSP585 RMSE was 1.7857 versus 1.6979 K. The density benefit cannot be explained solely by extra optimizer updates, but the comparison does not establish equality of compute or convergence across architectures.

#### Cross-GCM sparse future prediction

D0-to-D2 density increases reduced sparse future RMSE in 11/12 matched comparisons and all six SSP585 comparisons. The exception was BCC S1 under SSP245 (+0.37% RMSE). At D2, S2 had higher sparse future RMSE in five of six GCM–scenario comparisons; BCC SSP245 was the exception. These exceptions demonstrate dependence on target cohort and climate model.


In AWI, Pseudo-D2 S1/S2 summer RMSE was 1.4847/1.5295 K (SSP245) and 1.4631/1.5489 K (SSP585); D2-long gave 1.4260/1.4822 and 1.4551/1.5478 K. Relative to original D2, D2-long improved both RMSE and historical-P95 recall for S2, but worsened both for S1 in both scenarios. The mean capacity recall deficit narrowed from 12.62 to 4.78 pp (approximately 62%). Figure 2 shows the individual seed results for the exposure and CNN controls. The contrast is protocol-sensitive, not a clean causal decomposition of unique-date diversity and repeat exposure.

### 3.2 Extended capacity comparison

Across eight common summers and five seeds, the mean S2-minus-S1 RMSE is positive and recall difference negative for all six GCM–scenario cases. Table 1 reports paired estimates and joint 14-day seed/block sensitivity intervals (Fig. 1).

| GCM | SSP | RMSE difference (K) | Historical P95 recall (pp) | Relative P95 recall (pp) |
|---|---|---:|---:|---:|
| AWI | ssp245 | 0.0672 [0.0393, 0.1087] | -9.81 [-15.02, -4.86] | -11.56 [-17.15, -6.19] |
| AWI | ssp585 | 0.1299 [0.0936, 0.1851] | -8.96 [-12.06, -6.03] | -13.81 [-18.72, -8.30] |
| BCC-CSM2-MR | ssp245 | 0.0236 [-0.0372, 0.0889] | -9.51 [-22.94, 2.35] | -11.45 [-22.49, -0.30] |
| BCC-CSM2-MR | ssp585 | 0.0687 [-0.0193, 0.1903] | -8.88 [-18.61, -0.93] | -13.17 [-20.77, -5.20] |
| CAMS-CSM1-0 | ssp245 | 0.0279 [0.0143, 0.0408] | -1.88 [-11.87, 8.35] | -2.00 [-12.49, 8.29] |
| CAMS-CSM1-0 | ssp585 | 0.0360 [0.0112, 0.0596] | -3.43 [-11.78, 5.30] | -4.11 [-13.94, 6.58] |

Joint intervals exclude zero in four RMSE, three historical-P95 recall and four relative-P95 recall cases. The two recall counts are unchanged at seven-day blocks. The equal-case mean historical and relative recall deficits are 7.08 and 9.35 pp, respectively. CAMS recall intervals include zero in both scenarios and threshold definitions. The original three-seed, three-summer findings are retained as supplementary comparisons, rather than replacing the more extensive estimates.

### 3.3 Metric dependence and simple baselines

On the common eight-summer cohort, S1 mean RMSE is lower than persistence in all six cases; S2 is lower in five, with AWI SSP585 an exception (1.6040 versus 1.5303 K). Persistence has higher mean three-day recall than either FNO in all six cases under both thresholds. Historical threshold recall for S1 spans 52.57–78.80%, compared with persistence 79.30–91.40%; relative threshold recall spans 20.94–35.76% versus persistence 70.39–78.89%. These comparisons do not imply that persistence dominates on every metric. Precision and distributional bias must be considered jointly with recall; the full three- and five-day event results are archived in supplementary output. Relative thresholds remain retrospective pooled diagnostics, not estimates of a changing local decadal climate normal.

### 3.4 Optimization and architecture sensitivity

At D2 under the original protocol, the five-seed mean historical validation RMSE differences (S2 minus S1) are 0.02007, 0.02027 and 0.01587 K for AWI, BCC and CAMS, respectively. Exact empirical paired-seed bootstrap 95% sensitivity intervals are [0.01286, 0.02561], [0.00692, 0.03350] and [0.00591, 0.02373] K. Thirteen of 15 paired seeds have positive differences, and all leave-one-seed-out means remain positive. On the original three-seed subset, historical protocol selection changes the AWI difference from +0.01658 to -0.01615 K, BCC from +0.02343 to +0.01326 K and CAMS from +0.01916 to +0.00637 K. The selected AWI interval is [-0.03408, -0.00115] K. These intervals enumerate all ordered empirical seed draws (5^5 or 3^3), holding validation dates and selected protocols fixed; they do not account for selection uncertainty or independent historical test performance. The capacity disadvantage therefore exists on historical validation under the original protocol and cannot be attributed uniquely to future climate shift.

In the historical selection grid, BCC S1 and S2 and CAMS S2 select Adam 0.0003; CAMS S1 selects AdamW cosine plus weight decay. Mean historical standardized MSE improves in all four combinations relative to the original protocol. On the original three summers, the selected protocols yield S2-minus-S1 recall differences of -12.73/-7.74 pp in BCC and -19.89/-18.72 pp in CAMS (SSP245/585). AWI's earlier rate-only search selects 0.0003 for both architectures and gives -16.71/-11.85 pp. All six mean differences remain negative, but BCC deficits shrink while CAMS deficits enlarge. These comparisons use three seeds, different tuning grids for AWI versus the other models, and no new joint intervals.

The AWI CNN controls have historical validation RMSE 2.0314 and 2.0691 K for small and large models. Their future summer RMSE is 1.4695/1.4911 K (SSP245) and 1.3944/1.4359 K (SSP585), and recall is 76.17/74.18% and 84.66/83.70%. The CNN capacity recall deficits (1.99 and 0.96 pp) are much smaller than the matched FNO deficits (14.51 and 10.73 pp). The CNNs also show smaller upper-tail cold bias in the tested cohort. This is descriptive evidence of architecture/protocol sensitivity, not proof of a Fourier-specific mechanism or superiority across GCMs.

Across the matched three-summer cohort, exploratory paired seed-only sensitivity analysis compares the capacity contrast under each alternative protocol with the original FNO contrast, enumerating all 27 ordered resamples of seeds 11, 22 and 33. CNN minus FNO capacity recall contrasts are +12.52 pp [0.81, 22.02] and +9.77 pp [2.96, 15.45] for SSP245 and SSP585; corresponding RMSE contrast changes are -0.0515 K [-0.0855, -0.0260] and -0.1142 K [-0.1322, -0.0999]. Pseudo-D2 recall contrast changes are +6.64 pp [-1.18, 15.53] and +4.74 pp [2.63, 7.54]; D2-long changes are +10.97 pp [-15.28, 36.83] and +4.72 pp [-12.72, 21.64]. The longer-budget attenuation is thus descriptive and initialization-sensitive. Selected optimization changes recall contrasts by -2.20/-1.12 pp in AWI, +6.25/+8.46 pp in BCC, and -13.99/-11.98 pp in CAMS; intervals exclude zero for BCC SSP585 and both CAMS scenarios. These are unadjusted, exploratory empirical seed sensitivity intervals conditional on three fitted seed pairs, fixed summer dates and selected protocols, not temporal or selection-adjusted confidence intervals. Architecture seed labels do not imply equivalent initial weights. Full contrasts and individual seed effects are provided in the supplementary machine-readable results.

### 3.5 Spatial and temporal robustness

Restricting evaluation to native grid cells with at least 50% land retains positive mean S2-minus-S1 RMSE and negative mean event-day recall differences in all six GCM–scenario cases. The equal-case mean RMSE difference increases from 0.05889 to 0.06303 K, while historical P95 recall differences change from -7.08 to -6.27 pp and retrospective relative P95 differences from -9.35 to -8.09 pp. Fractional land weighting yields 0.06289 K, -6.27 pp and -8.13 pp, respectively, preserving all six mean effect directions (Fig. 3). These descriptive sensitivity comparisons do not include land-specific joint uncertainty intervals.

### 3.6 Limits of climate-shift attribution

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

#### Density-matched baselines and reference-shift uncertainty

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


## 4. Discussion

The benchmark demonstrates that more historical training dates generally improve sparse future prediction at fixed updates, while capacity comparisons depend on training protocol, evaluation cohort and architecture. The larger FNO has higher mean RMSE and lower mean hot-event recall in all six extended cases, but the joint intervals qualify the strength of these directional patterns. Persistence's high event recall despite generally worse RMSE emphasizes that aggregate temperature error is insufficient for selecting models for event fidelity. High recall alone is also insufficient: precision, tail bias and duration are complementary endpoints.

The optimizer and exposure controls show that capacity deficits are not invariant to training. Longer training improves the larger FNO but degrades the smaller model in AWI under the tested protocol; independent historical tuning changes the deficit in opposite directions across GCMs. The matched CNN comparison suggests that spatial architecture may influence the magnitude of event errors, but neither parameter matching nor the existing spectral diagnostics identifies a causal mechanism. The near-present comparison does not support a robust climate-shift amplification claim.

Limitations include one realization per GCM, eight nonconsecutive sampled summers rather than a full century, five fitted seeds for the core comparison, only three seeds for optimizer/exposure/CNN controls, and native-grid differences. Joint intervals are conditional on the chosen summers and models, not population-level climate uncertainty. Relative P95 thresholds are pooled retrospective estimates with fixed-threshold bootstrap inference. The land sensitivity uses fixed fields from different experiments for BCC and CAMS and lacks land-specific joint uncertainty intervals; the CNN controls are AWI-only and not independently tuned. The daily mean tas event definition is not a universal heatwave or health-risk metric. These are teacher-forced one-step predictions of simulated fields, not operational forecasts or autoregressive climate projections.

## 5. Conclusions

Increasing historical sampling density generally improves future RMSE in this benchmark. At fixed updates, the larger FNO has a consistent mean capacity disadvantage across the six extended cases, with heterogeneous joint uncertainty. Relative hot-event thresholds and persistence comparisons expose fidelity differences obscured by aggregate error. Training budget, optimizer choice and architecture materially alter the magnitude of these contrasts. The evidence supports reporting complementary metrics and protocol sensitivity rather than universal scaling or causal forcing claims.

## Data and code availability

Code: https://github.com/ys30/Climate-Shift-Neural-Operators-Scaling . The expanded 165-fit archive contains 221 source assets and 437 files (2,494,424,389 uncompressed bytes). All formal checkpoint SHA-256 hashes were checked against historical fit summaries, and the archive builder verified distinct checkpoints and ZIP integrity. The time-limited archive is available at https://github.com/ys30/Climate-Shift-Neural-Operators-Scaling/actions/runs/48196855397/artifacts/16234397554 . Permanent deposition and DOI remain pending. Exact dataset-version citations and final environment locks require verification.

## References

Working bibliography: references_verified.bib (publisher metadata still requires verification).

