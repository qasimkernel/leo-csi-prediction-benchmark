# LEO Satellite CSI Prediction: Neural Networks vs Classical Predictors

[![tests](https://github.com/qasimkernel/leo-csi-prediction-benchmark/actions/workflows/tests.yml/badge.svg)](https://github.com/qasimkernel/leo-csi-prediction-benchmark/actions/workflows/tests.yml)

A benchmark that asks one question: **when does a neural network beat a well-chosen classical predictor at predicting the next downlink channel frame of a LEO satellite?**

It reimplements and extends the 2D-CNN channel predictor of Bhandari, Vu and Chatzinotas (IEEE JSAC, 2024, Section IV-B; full reference below). This is **not the authors' code**. It is my reconstruction, built to be tested against theory.

> **Built with AI assistance.** I used an AI assistant to help write the code. I then reviewed it over several rounds, fixed the problems I found, and checked it with 20 automated tests, theoretical bounds that no method may beat, and a full 10-seed re-run. See [Checks](#how-the-results-are-checked).

## Results at a glance

All numbers are median NMSE on **new users** (users never seen in training), 10 seeds. NMSE is squared error divided by the power of the unpredictable part of the channel, so 1.0 means the error equals the random part itself. Lower is better.

| Channel | Best possible | Best classical | Neural net | What it shows |
| :-- | :--: | :--: | :--: | :-- |
| Stationary, memory 0.9 | 0.1000 | 0.1012 | 0.1014 | Linear is already near the best possible. Nets tie. |
| Stationary, memory 0.5 | 0.5000 | 0.5435 | 0.5494 | Linear wins by about 1%. |
| Noisy past, 0 dB | 0.3162 | 0.3854 | 0.3921 | Kalman bound never beaten. |
| **Doppler (unknown per user)** | **0.1000** | **0.1418** (phase tracking), 0.1593 (best linear) | **0.1298** | **Shared nets win: 9% to 19% lower error, 95% CI [7.7%, 10.3%] and [16.4%, 21.6%].** |
| Smooth Jakes (control) | ~0 | 0.00023 | 0.00026 | Linear wins, as theory says it should. |

Paper-style CNN (my reconstruction, 9,670 parameters): about 1.04 on users it trained on, but **about 20 on new users**, at every channel memory. Its output layer ties weights to user slots, so it memorises each slot's fixed direct-path phase. Theory predicts an error of about 21 for this mechanism, and I measured 19.9 to 20.5.

![Benchmark summary](figures/benchmark_summary.png)

Full tables, confidence intervals and verdict counts are in [RESULTS.md](RESULTS.md) and the 8-page [PDF report](report/rigorous_report.pdf). Raw numbers: [results/benchmark_results.json](results/benchmark_results.json).

### Three findings

1. **On smooth stationary channels, learning does not help.** Closed-form linear predictors sit near the best possible error, and neural networks tie them at best.
2. **Slot-based CNN output heads fail on new users** in my reconstruction. Sharing weights across users avoids this.
3. **With an unknown Doppler shift per user, small shared nonlinear networks win.** Predicting a rotating signal needs a multiplication (estimate the rotation, then apply it), which one shared linear rule cannot do. A linear network trained on the same data stays stuck at the linear limit, which is the control for this claim.

## How the results are checked

- **Bounds as a ruler:** an oracle, a steady-state Kalman bound or a physics floor for each channel. No method beat any bound. If one had, it would mean a bug.
- **Closed-form cross-checks:** every neural model that has a closed-form equivalent is compared against it. This caught a linear network that stalled 17x above the right answer because of badly scaled inputs (condition number about 5 x 10^5). Whitening the inputs fixed it.
- **Dead-run handling:** one dead training run in ten once inflated a mean about 12 times (1.25 against a median of 0.107). Each model now trains 3 times per seed, the best on validation is kept, medians are reported, and collapsed runs are counted.
- **No test-set tuning:** learning rate, restart choice and the strongest classical baseline are all chosen on validation frames only.
- **Paired statistics:** 10 paired seeds, 95% Student-t intervals. A win needs an interval entirely above zero and a gain of at least 2%.
- **Tests:** 20 tests across five files, including a regression test per section. They run automatically on every push.

## Run it

Needs Python 3.12 or newer (checked on 3.13). A CPU is enough.

```powershell
# Windows PowerShell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install pytest
```

```bash
# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt pytest
```

Then:

```bash
python -m pytest -q tests                       # about 2.5 minutes
python -m src.models --quick --out results/quick_results.json   # about 2 minutes
python -m src.models --out results/benchmark_results.json --seeds 10 --steps 3000   # about 11.7 hours on a CPU
python -m src.export_report --in results/benchmark_results.json   # rebuilds RESULTS.md, figure and PDF in seconds
```

The full run used `--steps 3000 --restarts 3` and took 11.69 hours.

## Repository layout

| Path | What it holds |
| :-- | :-- |
| `src/physics.py` | Channel generators (stationary AR(1) Rician, noisy CSI, Doppler, Jakes) and data splits |
| `src/baselines.py` | 13 scalable classical baselines, one per-user baseline (including a phase-tracking predictor), and the oracle and Kalman bounds |
| `src/models.py` | Neural models, training loop, and the benchmark runner |
| `src/export_report.py` | Statistics, verdicts, figure, PDF and `RESULTS.md` |
| `tests/` | Unit, smoke and regression tests |
| `results/` | Raw and analysed benchmark output |

## Limitations

- **Synthetic channel.** A single-antenna Rician model, not a full multi-beam satellite link or real measurements.
- **Constant Doppler per user.** A real LEO pass sweeps Doppler from positive to negative. My Doppler result is about *unknown* Doppler, not about a real pass.
- **One-step prediction only**, with short windows (1, 4 or 8 past frames). No GRU, temporal CNN or transformer.
- **The phase-tracking baseline is simple.** A Kalman or extended Kalman filter might narrow the 9% gap.
- **The skip-connection variant** of the paper-style CNN is worse than copying the last frame at low channel memory. I did not isolate the cause.
- **The 20 on new users is a statement about my reconstruction**, not about the paper. I do not have the authors' code, and their setup may differ.

## Next steps

Replace constant Doppler with a LEO-pass curve, add a GRU and a temporal CNN with weights shared across users, add a Kalman baseline, and predict several frames ahead.

## Reference

S. Bhandari, T. X. Vu and S. Chatzinotas, "User-Centric Flexible Resource Management Framework for LEO Satellites With Fully Regenerative Payload," *IEEE Journal on Selected Areas in Communications*, vol. 42, no. 5, pp. 1246-1261, May 2024.

## License

MIT. See [LICENSE](LICENSE).
