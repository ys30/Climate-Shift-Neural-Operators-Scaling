# Experiment registry

All runs are in [Climate-Shift-Neural-Operators-Scaling](https://github.com/ys30/Climate-Shift-Neural-Operators-Scaling/actions). Run IDs are immutable references, but artifact retention is finite. Success refers to the verified workflow conclusion, not a guarantee of scientific validity.

| Stage | Run ID | Contents |
|---|---:|---|
| AWI historical baseline fit | [46513382306](https://github.com/ys30/Climate-Shift-Neural-Operators-Scaling/actions/runs/46513382306) | S0/S1, three seeds |
| AWI historical audit | [46557086795](https://github.com/ys30/Climate-Shift-Neural-Operators-Scaling/actions/runs/46557086795) | six checkpoints and rearchived historical cohort |
| AWI baseline SSP | [46557641794](https://github.com/ys30/Climate-Shift-Neural-Operators-Scaling/actions/runs/46557641794) | frozen sparse SSP |
| AWI tail-weighted fit | [46562684649](https://github.com/ys30/Climate-Shift-Neural-Operators-Scaling/actions/runs/46562684649) | S0/S1, weight 3 |
| AWI tail SSP | [46566879127](https://github.com/ys30/Climate-Shift-Neural-Operators-Scaling/actions/runs/46566879127) | tail loss sensitivity |
| AWI S2 fit and SSP | [46566850994](https://github.com/ys30/Climate-Shift-Neural-Operators-Scaling/actions/runs/46566850994), [46698122200](https://github.com/ys30/Climate-Shift-Neural-Operators-Scaling/actions/runs/46698122200) | capacity |
| AWI S3 fit and SSP | [46698081398](https://github.com/ys30/Climate-Shift-Neural-Operators-Scaling/actions/runs/46698081398), [46713111042](https://github.com/ys30/Climate-Shift-Neural-Operators-Scaling/actions/runs/46713111042) | capacity |
| AWI S4 fit and SSP | [46706937187](https://github.com/ys30/Climate-Shift-Neural-Operators-Scaling/actions/runs/46706937187), [46730156706](https://github.com/ys30/Climate-Shift-Neural-Operators-Scaling/actions/runs/46730156706) | capacity |
| AWI nested density data | [46730268545](https://github.com/ys30/Climate-Shift-Neural-Operators-Scaling/actions/runs/46730268545) | D1/D2, exact D0 overlap |
| AWI fixed-epoch density fit | [46741600404](https://github.com/ys30/Climate-Shift-Neural-Operators-Scaling/actions/runs/46741600404) | 9 completed, 3 timed out |
| AWI segmented recovery | [46958347216](https://github.com/ys30/Climate-Shift-Neural-Operators-Scaling/actions/runs/46958347216), [47036264507](https://github.com/ys30/Climate-Shift-Neural-Operators-Scaling/actions/runs/47036264507) | stage 25 saved; safe-load fix and stages 50–100 completed |
| AWI fixed-epoch SSP | [46961693890](https://github.com/ys30/Climate-Shift-Neural-Operators-Scaling/actions/runs/46961693890), [47141363449](https://github.com/ys30/Climate-Shift-Neural-Operators-Scaling/actions/runs/47141363449) | all 12 density arms evaluated |
| AWI fixed-step fit and SSP | [46960006746](https://github.com/ys30/Climate-Shift-Neural-Operators-Scaling/actions/runs/46960006746), [47037208496](https://github.com/ys30/Climate-Shift-Neural-Operators-Scaling/actions/runs/47037208496) | 12 density arms |
| AWI spectral/conditional/summer | [47153935445](https://github.com/ys30/Climate-Shift-Neural-Operators-Scaling/actions/runs/47153935445), [47156580608](https://github.com/ys30/Climate-Shift-Neural-Operators-Scaling/actions/runs/47156580608), [47159954810](https://github.com/ys30/Climate-Shift-Neural-Operators-Scaling/actions/runs/47159954810) | frozen diagnostics |
| BCC/CAMS source export | [47164374779](https://github.com/ys30/Climate-Shift-Neural-Operators-Scaling/actions/runs/47164374779) | six nested NPZs |
| BCC/CAMS formal fit | [47222473364](https://github.com/ys30/Climate-Shift-Neural-Operators-Scaling/actions/runs/47222473364) | 36 models |
| AWI S2 density fit | [47222481408](https://github.com/ys30/Climate-Shift-Neural-Operators-Scaling/actions/runs/47222481408) | six models |
| Cross-GCM sparse SSP | [47435135093](https://github.com/ys30/Climate-Shift-Neural-Operators-Scaling/actions/runs/47435135093), [47435170596](https://github.com/ys30/Climate-Shift-Neural-Operators-Scaling/actions/runs/47435170596) | 42 new models |
| Cross-GCM summer | [47436858961](https://github.com/ys30/Climate-Shift-Neural-Operators-Scaling/actions/runs/47436858961), [47464621317](https://github.com/ys30/Climate-Shift-Neural-Operators-Scaling/actions/runs/47464621317) | 42 additional summer models |
| Fixed-seed bootstrap | [47469787693](https://github.com/ys30/Climate-Shift-Neural-Operators-Scaling/actions/runs/47469787693), [47469758242](https://github.com/ys30/Climate-Shift-Neural-Operators-Scaling/actions/runs/47469758242) | 48 models |
| Seed/block robustness | [47489644323](https://github.com/ys30/Climate-Shift-Neural-Operators-Scaling/actions/runs/47489644323), [47489651559](https://github.com/ys30/Climate-Shift-Neural-Operators-Scaling/actions/runs/47489651559) | 48 models |
| Core report | [47494015215](https://github.com/ys30/Climate-Shift-Neural-Operators-Scaling/actions/runs/47494015215) | [figure/table artifact](https://github.com/ys30/Climate-Shift-Neural-Operators-Scaling/actions/runs/47494015215/artifacts/15921244899) |

## Inventory accounting

87 = 15 AWI standard-loss D0 fits (five architectures × three seeds) + 6 AWI tail-weighted D0 fits + 12 AWI fixed-epoch dense fits + 12 AWI fixed-step dense S1/S4 fits + 36 BCC/CAMS fits + 6 AWI fixed-step dense S2 fits. Failed attempts and pilots are not counted. The 54 common-factorial fits and 54 continuous-summer evaluated fits are overlapping subsets, not additive.

## Remaining reproducibility tasks

Archive durable data/checkpoints with checksums, package dependency versions, independently test segmented restart equivalence, verify full source-to-table replay, and obtain a persistent archive DOI. No DOI is assigned yet.

## Post-freeze supplementary evaluation and publication audit

| Stage | Run ID | Scope |
|---|---|---|
| Independent SSP reference | 47498492286, 47498427602 | 54 common-factorial frozen fits |
| Matched statistical baselines and shift sensitivity | 47555043435, 47555051658 | 72 configuration-period comparisons |
| Manuscript figures | 47557269732 | Figures 1–6 and S1 |
| Training convergence audit | 47570542335 | 54 fits, 5,400 history records |
| Event duration sensitivity | 47571633399, 47571641786 | 48 frozen fits, 3/5-day definitions |
| AWI learning rate sensitivity training | 47577893631 | 12 supplementary fits |
| AWI learning rate future evaluation | 47587663963 | 18 fits including six existing controls |

Final inventory: 99 completed formal fits = 87 primary + 12 supplementary learning-rate fits. No additional pilots or failed/restarted partial attempts counted. The historically selected rate is 0.0003 for both AWI architectures among the three tested rates; high-rate recall reversals are retained. Main cross-GCM results remain conditional on the primary 0.001 protocol. Archived summaries in experiments/ are not substitutes for per-seed full evaluation artifacts or checkpoint archives.

## Verified publication reproducibility audits
- Publication archive: run 47594961629, artifact 15964344554. 99/99 checkpoint hashes, 140 assets, 282 files, 1,793,516,445 uncompressed bytes; ZIP integrity passed. Permanent DOI not yet assigned.
- S4-D2 restart regression: run 47596201156, artifact 15966138331. Four uninterrupted vs 2+2 epochs, seed 11, exact best tensors and loss histories, epoch 3, RMSE 2.010189493575901 K. Short same-runner test only.
- Figure 7: run 47592174749, artifact 15963048291, generated successfully; independent visual inspection pending.
- Original dependency versions and complete independent source-to-table replay remain outstanding.
