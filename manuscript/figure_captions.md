# Figure captions — submission candidate

**Figure 1. Experimental design.** Three native-grid CMIP6 models, nested historical source-date cohorts (900, 1,800, 3,600 pairs), unchanged historical validation and frozen future evaluation. Common S1/S2 factorial uses 11,300 optimizer updates. Actual preceding-day simulated temperature is input; predictions are one-step, not autoregressive.

**Figure 2. AWI capacity scaling.** Historical validation and sparse future temperature error across the five FNO capacities, under the primary learning rate and standard loss. Means across three seeds. Capacity and optimizer protocol are not interchangeable with compute.

**Figure 3. Data density and training budget.** AWI density contrasts under full-epoch and fixed-update protocols. Fixed epochs increase update counts with density; fixed updates do not equalize FLOPs between architectures.

**Figure 4. Cross-GCM generalization.** Matched architecture-density contrasts on sparse SSP245/585 targets. Three GCMs and three seeds per configuration. The BCC SSP245 exceptions are retained.

**Figure 5. Extreme-event fidelity and conditional error.** Continuous summer event-day recall and precision for S1/S2 at D2; separate AWI sparse SSP585 conditional MSE decomposition for S1/S4 at D2. The panels use different cohorts and architecture contrasts and must not be treated as a single paired comparison.

**Figure 6. Statistical robustness.** Primary capacity and density-interaction contrasts with conditional temporal block and joint seed/time sensitivity intervals. Inference is conditional on the sampled years, GCMs and seeds; exploratory multiplicity adjustment does not remove model-selection or climate-sampling uncertainty.

**Figure 7. Learning-rate sensitivity.** AWI D2 historical validation and future summer RMSE (a–c), three- and five-day event recall (d–e), and S2 relative RMSE change at historically selected rate 0.0003 (f). Three-seed means; no independent uncertainty intervals. High-rate recall reversals are retained.

**Figure S1. Reference-to-future capacity contrast.** D2 difference in S2-minus-S1 RMSE between simulated 2015–2024 reference and sparse future cohorts. Joint month/seed intervals include zero in all six cases.

**Figure S2. Training dynamics.** Nine GCM-density panels, S1 and S2 standardized validation MSE across 100 intervals of 113 optimizer updates. Curves show three-seed means and seed ranges, not confidence intervals.

Caption draft based on plotting code and verified summaries; panel order, legend wording and rendering must be checked against actual exported figures before submission.
