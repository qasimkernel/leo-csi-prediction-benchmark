# LEO Satellite Downlink CSI Prediction Benchmark

Reimplementation and rigorous extension (not the authors' official code) of the 2D-CNN downlink CSI predictor in this reconstruction of S. Bhandari, T. X. Vu, and S. Chatzinotas, *"User-Centric Flexible Resource Management Framework for LEO Satellites With Fully Regenerative Payload,"* **IEEE Journal on Selected Areas in Communications (JSAC)**, Vol. 42, No. 5, pp. 1246–1261, May 2024 (Section IV-B).

*Note: Built with AI assistance; all mathematical specifications, channel generators, statistical tests, and numerical outputs were independently verified via automated unit and regression tests.*

## Experimental Constants & Protocol
- **Geometry & Channel:** `U = 45` users, `D = 660` frames (`460 Train / 100 Val / 99 Test`), Rician `KAPPA = 10.0`, `ALPHA_U = 0.231`.
- **Single Normalization Yardstick:** `SIG2 = 0.010500` (`NMSE = MSE / sigma^2`).
- **Three-Way Paired Seeds (`s = 0..9`):** Trained on `seed = 100 + s` (3 restarts per seed, best validation checkpoint kept); evaluated on Same Users (`100 + s`), Shuffled Users (`100 + s` with permuted user rows), and New Users (`300 + s`).
- **Measured Runtimes:** Full 10-seed benchmark compute time recorded in `results/benchmark_results.json` is `42080.6s` (`11.69 hours`, `--steps 3000`, `--restarts 3`). Fast `--quick` mode (`1` LR `3e-3`, `1` restart, `3` seeds, `500` steps, `Main + B7` only): run `--quick` to measure on your hardware.
- **Statistical Verdict & Collapse Rules:** Best scalable baseline is chosen strictly by lowest mean validation NMSE. Neural models are compared via paired 95% Student-$t$ CIs (`df = 9`): `WIN` (CI $> 0$, gain $\ge 2.0\%$), `LOSS` (CI $< 0$, loss $\ge 2.0\%$), `inconclusive (high variance)` ($|\text{gain}| \ge 2.0\%$ with CI straddling $0$), or `practical tie` ($|\text{gain}| < 2.0\%$). A seed is flagged collapsed when `NMSE > 5 * median` and `NMSE > 1.0`. **Tables below report medians across seeds; relative gains and 95% CIs are computed from paired means.**

## Known Assumptions & Priors
| Method / Family | Uses Known `LOS_AMP` Prior? | Uses User Index / Ordering? | Training / Fitting Data |
| :--- | :---: | :---: | :--- |
| `CF_LS_Kproj_EstR` *(main prior-free linear baseline)* | **No** (estimates radius from `X_train`) | **No** (permutation-equivariant) | Closed-form shared ridge LS on `seed = 100 + s` |
| `Derot_Phase_K` *(classical phase-tracking baseline)* | **No** | **No** (permutation-equivariant) | Per-user Doppler derotation + LS real scalars `(a, b)` on `X_train` |
| `CF_LS_Kproj` & `Proj_LoS` | **Yes** (projects onto known `LOS_AMP`) | **No** (permutation-equivariant) | Closed-form / analytical ring projection |
| `Shared_CNN`, `Shared_Lin` *(ZCA-whitened)*, `Shared_MLP`, `Res_WinMean` | **No** | **No** (permutation-equivariant) | Standardized / whitened `X_train` (`seed = 100 + s`) |
| `Paper_CNN` & `Paper_CNN_Skip` *(in this reconstruction, 9,670 params, no `Tanh`)* | **No** | **Yes** (flattened `Linear(88, 90)` head) | Standardized `X_train` (`seed = 100 + s`) |
| `LS_PerUser_K` & `Res_PerUser` | **No** | **Yes** (per-user parameters; `N/A on new users`) | Fitted per user on `seed = 100 + s` |

## Verdict Summary by Model Family (Core Regimes: Main, B4–B7; Ablations B2/B3 Excluded)
| Model Family | `WIN` | `practical tie` | `inconclusive (high variance)` | `LOSS` |
| :--- | :---: | :---: | :---: | :---: |
| Slot-Head / Pooled 2D-CNNs | 0 | 2 | 0 | 42 |
| Permutation-Equivariant Neural | 3 | 34 | 1 | 22 |
| Spatial-Conv Residual | 1 | 4 | 0 | 14 |

## Programmatic Conclusions (Generated From `results/benchmark_results.json`)
- 1. New-User Verdicts by Model Family Across Core Regimes (Main, B4-B7; ablations B2/B3 excluded): Slot-Head / Pooled 2D-CNNs: WIN=0, tie=2, inconclusive=0, LOSS=42 | Permutation-Equivariant Neural: WIN=3, tie=34, inconclusive=1, LOSS=22 | Spatial-Conv Residual: WIN=1, tie=4, inconclusive=0, LOSS=14.
- 2. Doppler K=4 Paired-Mean Gain (Res_WinMean): 9.00% to 18.98% depending on the comparator — +9.00% vs. Derot_Phase_K (95% CI: [+7.68%, +10.33%], verdict=WIN) and +18.98% vs. CF_LS_Kproj_EstR (95% CI: [+16.39%, +21.57%], verdict=WIN).
- 3. Main Section Median New-User NMSE (Paper_CNN vs Shared_CNN vs CF_LS_Kproj_EstR): ar1_rho_0.9: Paper_CNN=20.5051, Shared_CNN=0.1020, CF_LS_Kproj_EstR=0.1012; ar1_rho_0.5: Paper_CNN=20.0042, Shared_CNN=0.5527, CF_LS_Kproj_EstR=0.5435; ar1_rho_0.25: Paper_CNN=20.0399, Shared_CNN=0.8943, CF_LS_Kproj_EstR=0.8773; ar1_rho_0.0: Paper_CNN=19.9307, Shared_CNN=1.5798, CF_LS_Kproj_EstR=1.5152.
- 4. Main Section Permutation Sensitivity (Paper_CNN Median Shuffled/Same NMSE Ratio): ar1_rho_0.9: 20.21x; ar1_rho_0.5: 22.36x; ar1_rho_0.25: 20.39x; ar1_rho_0.0: 19.16x.
- 5. Collapsed-Seed Audit Across Core Regimes (NMSE > 5x median & > 1.0 after 3-restart val selection): total=1 [B4/rand_los_rho_0.5/Shared_CNN=1]
- 6. Measured Benchmark Compute Time From JSON elapsed_sec: 42080.6s (11.69 hours).

## Main Section Summary (`K = 1`, Median New-User NMSE & Collapsed Seeds `c/10`)
| Regime | Bound *(not a method)* | `CF_LS_Kproj_EstR` *(prior-free)* | `Shared_CNN` | `Res_WinMean` | `Paper_CNN_Skip` *(in this reconstruction)* | `Paper_CNN` *(in this reconstruction)* | `Paper_CNN` Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ar1_rho_0.9` | `0.1000` (oracle bound, not a method) | `0.1012` | `0.1020` (`c=0/10`) | `0.1014` (`c=0/10`) | `0.1027` (`c=0/10`) | `20.5051` (`c=0/10`) | **LOSS** |
| `ar1_rho_0.5` | `0.5000` (oracle bound, not a method) | `0.5435` | `0.5527` (`c=0/10`) | `0.5494` (`c=0/10`) | `0.6221` (`c=0/10`) | `20.0042` (`c=0/10`) | **LOSS** |
| `ar1_rho_0.25` | `0.7500` (oracle bound, not a method) | `0.8773` | `0.8943` (`c=0/10`) | `0.8908` (`c=0/10`) | `1.1769` (`c=0/10`) | `20.0399` (`c=0/10`) | **LOSS** |
| `ar1_rho_0.0` | `1.0000` (oracle (LoS known), not a method) | `1.5152` | `1.5798` (`c=0/10`) | `1.5725` (`c=0/10`) | `2.6572` (`c=0/10`) | `19.9307` (`c=0/10`) | **LOSS** |

*Note on `Paper_CNN_Skip`: `Paper_CNN_Skip` is worse than copying the previous frame (`Copy_Prev`) at low $\rho$ and on Doppler; the cause was not isolated.*

## Section B7 Summary (`K = 4`, Median New-User NMSE, Gap to Floor & Collapsed Seeds `c/10`)
| Regime | Theoretical Floor *(not a method)* | `CF_LS_Kproj_EstR` *(linear)* | `Derot_Phase_K` *(phase-tracking)* | `Shared_CNN` (`c`) | `Res_WinMean` (`c`) | `Paper_CNN_Skip` (`c`) | `Res_WinMean` Verdict vs Val-Best |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `doppler_K_4` | `0.1000` | `0.1593` | `0.1418` | `0.1342` (`c=0`) | `0.1298` (`c=0`) | `0.4548` (`c=0`) | **WIN** |
| `jakes_K_4` | `0.0000` | `0.0002` | `0.1331` | `0.0031` (`c=0`) | `0.0003` (`c=0`) | `0.2595` (`c=0`) | **LOSS** |

### Doppler `K = 4` Gain Breakdown (Table Shows Medians; Relative Gains & 95% CIs Use Paired Means)
- **Headline Range:** On `doppler_K_4`, `Res_WinMean` reduces New-User NMSE by **`9.00%` to `18.98%` depending on the comparator** (paired-mean relative gain, `df = 9`).
- **vs. `CF_LS_Kproj_EstR` (best prior-free linear baseline):** **`+18.98%`** paired-mean relative gain (`95% CI` on NMSE diff: `[+0.0261, +0.0343]`, relative `95% CI`: `[+16.39%, +21.57%]`, verdict: **`WIN`**).
- **vs. `Derot_Phase_K` (classical phase-tracking baseline):** **`+9.00%`** paired-mean relative gain (`95% CI` on NMSE diff: `[+0.0109, +0.0146]`, relative `95% CI`: `[+7.68%, +10.33%]`, verdict: **`WIN`**).

## Optimization & Conditioning Note (`Shared_Lin` vs. `CF_Shared_LS`)
- On standardized Jakes `K = 4` features, the empirical feature covariance matrix has eigenvalues `4.41, 3.43, 0.075, 0.073, 0.0045, 0.0044, 1e-5, 1e-5` (condition number $\approx 5 \times 10^5$), which caused unwhitened coordinate-wise Adam to stall at `0.0044` NMSE against closed-form `CF_Shared_LS` (`0.0002`). Training `Shared_Lin` on ZCA-whitened training features (`cov = I`, condition `1.0`) eliminates this optimizer gap so `Shared_Lin` matches `CF_Shared_LS`.

## Limitations
- **Synthetic Channel Abstraction:** Evaluates single-antenna small-scale Rician fading (`U = 45`, `1 Hz` frame sampling) rather than full multi-beam precoding, orbital slant-range geometry, or hardware impairments.
- **Constant Per-User Doppler:** Doppler is constant per user, not a real LEO pass.
- **Short-Horizon One-Step Prediction:** Focuses on 1-step ahead prediction (`offset = 1`, plus `offset in {0, 2}` in Section B8) rather than multi-slot recursive rollout.
- **Window Length Scope:** Multi-frame experiments evaluate `K in {1, 4, 8}`; longer sequence models (state-space or transformer architectures) are outside the current scope.

## Reproducing the Benchmark
```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m tests.test_physics
python -m tests.test_baselines
python -m tests.test_models
python -m tests.test_export_report
python -m tests.test_regression
# Fast check (run `--quick` to measure on your hardware; 1 LR 3e-3, 1 restart, 3 seeds, 500 steps, Main + B7 only):
python -m src.models --quick --out results/quick_results.json
# Full 10-seed benchmark (default --steps 3000 --restarts 3):
python -m src.models --out results/benchmark_results.json --seeds 10 --steps 3000
python -m src.export_report --in results/benchmark_results.json
```
