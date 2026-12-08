# Original benchmark sensitivity results (retained from v0.9)

These are the original three-seed and three-summer analyses, not the extended primary inference.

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

