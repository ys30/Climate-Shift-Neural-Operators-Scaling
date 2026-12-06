# Training environment reconstruction

All eleven formal training workflow families were sampled using one successful original job per run. Each sampled log reports Ubuntu 26.04, setup-python 3.11, and the same explicitly installed NumPy and CPU PyTorch dependency versions listed in requirements-training-reconstructed.txt.

| Run | Sampled job |
|---|---|
| 47577893631 | 145855356204 |
| 47222473364 | 144668042905 |
| 47222481408 | 144668065637 |
| 47036264507 | 144013116711 |
| 46960006746 | 143745025282 |
| 46741600404 | 142979958319 |
| 46706937187 | 142855532128 |
| 46698081398 | 142823576686 |
| 46566850994 | 142367856066 |
| 46562684649 | 142353866661 |
| 46513382306 | 142182359566 |

This is a reconstructed dependency specification, not a complete original pip freeze, wheel hash lock, runner image digest, or proof that every matrix job had identical dependencies. Exact CPU microarchitecture, Python patch version and preinstalled packages are not established by the sampled installation lines. Evaluation and data export have additional dependencies (xarray, zarr, gcsfs, cftime); their environments require separate reconstruction. The short restart regression independently reports torch 2.15.0+cpu and NumPy 2.4.6.

## Reproduction
Use Python 3.11 on Linux with a fresh virtual environment, install the reconstructed training requirements, and run the relevant historical-only fitter with PYTHONPATH=src. Refer to the experiment registry for data hashes and original commands. Do not substitute newer package versions silently. Verify availability of these historical wheels before claiming installation reproducibility.
