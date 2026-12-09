# Adaptive Differential Learning for Rough-Bergomi Calibration

A reproducible research codebase for testing whether **differentially supervised neural surrogates** improve rough-Bergomi implied-volatility approximation and, more importantly, **inverse parameter calibration**.

The package is deliberately designed around controlled ablations rather than a single black-box model.

## Research question

For rough-Bergomi parameters

\[
\theta=(H,\eta,\rho,\xi_0),
\]

compare an ordinary neural implied-volatility surrogate with derivative-supervised surrogates that learn both

\[
\sigma_{\mathrm{imp}}(\theta,k,T)
\]

and

\[
\frac{\partial \sigma_{\mathrm{imp}}}{\partial H},\quad
\frac{\partial \sigma_{\mathrm{imp}}}{\partial \eta},\quad
\frac{\partial \sigma_{\mathrm{imp}}}{\partial \rho},\quad
\frac{\partial \sigma_{\mathrm{imp}}}{\partial \xi_0}.
\]

The primary scientific endpoint is not merely IV RMSE. It is whether differential supervision improves recovery of the latent model parameters from unseen volatility surfaces.

## Model

The implementation uses the parsimonious constant-forward-variance rough-Bergomi specification

\[
dS_t=S_t\sqrt{V_t}\,dZ_t,
\]

\[
V_t=\xi_0\exp\left(\eta Y_t-\frac12\eta^2t^{2H}\right),
\]

\[
Y_t=\sqrt{2H}\int_0^t(t-s)^{H-1/2}\,dW_s,
\qquad d\langle Z,W\rangle_t=\rho\,dt.
\]

The code intentionally treats \(\xi_0\) as a scalar. A functional forward-variance curve is a natural extension, but adding it to the first paper would mix the main differential-learning question with a separate high-dimensional inverse problem.

## Numerical design

### Differentiable rough driver

`rough_dml/rb.py` uses a differentiable **kappa=1 hybrid discretization**:

- the newest singular Volterra cell is sampled exactly conditional on its Brownian increment;
- older cells use cell-average power-kernel weights;
- the construction remains differentiable with respect to \(H\).

This avoids using a plain forward Riemann approximation at the kernel singularity.

### Stable implied-volatility labels

For \(k=\log(K/F)<0\), Monte Carlo uses the **OTM put payoff** and converts it to the equivalent call price with put-call parity. For \(k\ge0\), it uses the OTM call payoff. This substantially reduces numerical cancellation in short-dated ITM calls.

AAD is applied to the Monte Carlo price. IV derivatives then use

\[
\frac{\partial \sigma_{\mathrm{imp}}}{\partial \theta_j}
=
\frac{\partial C/\partial \theta_j}{\mathrm{Vega}_{BS}}.
\]

Observations with nearly zero Black-Scholes Vega are rejected rather than retained with unstable derivative labels.

### Antithetic common random numbers

Synthetic labels use antithetic paths. Gradient checks use the same random numbers in AAD and central finite differences.

## Controlled model comparison

The full pipeline trains four models with the **same MLP architecture and the same scaler fitted to the uniform training set**:

1. `nn_uniform` — ordinary IV supervision only.
2. `dml_fixed_uniform` — IV plus fixed-weight derivative supervision.
3. `dml_adaptive_uniform` — IV plus adaptive derivative-loss weighting.
4. `dml_adaptive_short` — adaptive DML trained with a short-maturity-aware design.

The common scaler is important: the short-maturity ablation must not obtain a different coordinate system simply because its sampling distribution differs.

## Adaptive derivative weighting

Derivative targets are first transformed consistently under input/output standardization. The adaptive scheduler then measures **relative learning progress**, not raw physical scale.

After an approximately one-epoch burn-in, each derivative loss receives a weight proportional to its remaining loss relative to its burn-in EMA reference. Weights are normalized to unit mean and clipped. A separate half-cosine warm-up increases the global differential-loss coefficient from zero to `lambda_max`.

This gives a clean comparison among:

- no differential loss;
- fixed differential loss;
- adaptive differential loss.

## Experiments produced automatically

A full run creates:

- uniform synthetic training data;
- short-maturity-aware synthetic training data;
- validation and held-out test data;
- IV RMSE/MAE by maturity region;
- derivative RMSE/MAE for all four model parameters;
- paired bootstrap confidence intervals against the ordinary NN;
- synthetic parameter-recovery experiments;
- noisy-surface calibration experiments;
- optional direct differentiable-MC calibration baseline;
- inference timing;
- Monte Carlo label-error diagnostics;
- time-discretization diagnostics;
- publication-ready CSV outputs and basic figures;
- a generated `REPORT.md`.

## Installation

From the project directory:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -e .
```

On Windows, activate the virtual environment with the corresponding `Scripts` command.

## Verify the implementation first

```bash
pytest -q
```

The tests cover:

- Black-Scholes IV round-trip accuracy;
- rough-driver terminal variance;
- AAD price gradients versus common-random-number central finite differences;
- finite IV parameter sensitivities;
- derivative-scaling round trips.

## Smoke run

Use this only to verify the software pipeline:

```bash
python3 run_research.py \
  --profile smoke \
  --root outputs/smoke \
  --device auto \
  --force-data \
  --force-train
```

The tiny smoke profile is **not** suitable for scientific conclusions.

## Standard research run

```bash
python3 run_research.py \
  --profile standard \
  --root outputs/standard \
  --device auto
```

The run is resumable: existing datasets and trained models are reused unless `--force-data` or `--force-train` is supplied.

## Paper-scale run

```bash
python3 run_research.py \
  --profile paper \
  --root outputs/paper \
  --device cuda
```

`paper.yaml` deliberately uses substantially larger Monte Carlo samples, finer rough-path grids, more synthetic surfaces, more calibration starts, repeated noise experiments, and the optional direct-MC/AAD calibration baseline. Adjust it to the actual hardware and convergence diagnostics rather than treating those numbers as universally optimal.

## Apple Silicon note

The Monte Carlo/AAD label engine defaults to float64. If `--device auto` resolves to Apple MPS, the simulator automatically performs float64 MC/AAD work on CPU, while float32 neural-network training and surrogate calibration may still use MPS.

You can force everything onto CPU with:

```bash
python3 run_research.py --profile standard --root outputs/standard --device cpu
```

## Output structure

A normal run creates approximately:

```text
outputs/standard/
├── resolved_config.json
├── REPORT.md
├── data/
│   ├── train_uniform.npz
│   ├── train_short.npz
│   ├── val.npz
│   └── test.npz
├── models/
│   ├── nn_uniform.pt
│   ├── dml_fixed_uniform.pt
│   ├── dml_adaptive_uniform.pt
│   ├── dml_adaptive_short.pt
│   └── *_history.csv
├── evaluation/
│   ├── test_metrics.csv
│   ├── paired_bootstrap_rmse.csv
│   ├── inference_benchmark.json
│   └── predictions_*.csv
├── calibration/
│   ├── parameter_recovery_raw.csv
│   └── parameter_recovery_summary.csv
├── quality/
│   ├── label_mc_error_summary.csv
│   └── discretization_study.csv
└── figures/
    ├── learning_curves.png
    ├── test_iv_rmse.png
    └── parameter_recovery.png
```

## Real SPX / OptionMetrics validation

The code does **not** bundle or scrape OptionMetrics data. Export the required quotes from your licensed data source and create a CSV with:

```text
date,maturity,implied_vol,log_moneyness
2025-01-02,0.0822,0.1915,-0.10
...
```

or provide `strike` and `forward` instead of `log_moneyness`.

Then calibrate a trained surrogate day by day:

```bash
python3 calibrate_market.py \
  --csv my_spx_iv.csv \
  --model outputs/standard/models/dml_adaptive_uniform.pt \
  --config configs/standard.yaml \
  --output outputs/market \
  --device auto
```

The resulting `market_daily_calibration.csv` contains daily calibrated \(H,\eta,\rho,\xi_0\), IV RMSE, quote count, and absolute daily parameter changes. That allows the empirical paper to report both fit and parameter stability.

## Recommended paper tables

### Table 1 — surrogate accuracy

Use `evaluation/test_metrics.csv`.

Report overall and maturity-bucket IV RMSE plus derivative errors.

### Table 2 — paired comparison

Use `evaluation/paired_bootstrap_rmse.csv`.

Do not claim improvement merely because a point estimate is smaller; inspect the paired interval.

### Table 3 — inverse parameter recovery

Use `calibration/parameter_recovery_summary.csv`.

The main endpoint should be the normalized parameter-recovery error and individual errors in \(H,\eta,\rho,\xi_0\).

### Table 4 — noise robustness

Use rows grouped by `noise_sd` in the recovery results.

### Table 5 — numerical validation

Use `quality/label_mc_error_summary.csv` and `quality/discretization_study.csv`.

The simulator labels are numerical approximations, not exact truth. This table is important for a serious rough-volatility paper.

### Table 6 — real-market daily calibration

Use `market_daily_calibration.csv` after supplying SPX data.

## What should count as a positive result?

A convincing result is not simply

> DML has lower test IV RMSE than an ordinary NN.

The stronger finding would be:

1. held-out IV accuracy is at least competitive;
2. derivative accuracy improves materially;
3. synthetic inverse recovery improves across many unseen surfaces;
4. the advantage survives observation noise;
5. short-maturity results improve where roughness is most informative;
6. conclusions are stable to a finer rough-path discretization;
7. real-data daily parameters are not pathologically unstable.

If adaptive weighting fails to beat fixed DML, report it. The code is intentionally designed to allow the proposed method to lose.

## Scope limitations

This implementation does **not** claim:

- an exact rough-Bergomi simulator;
- an exact implied-volatility ground truth;
- that scalar \(\xi_0\) is sufficient for all market surfaces;
- that a short-maturity-aware sampling distribution must improve global RMSE;
- that synthetic success guarantees real-market superiority;
- that the current adaptive weighting rule is theoretically optimal.

Those are research questions or limitations, not assumptions to hide.

## Main methodological references

The code design is motivated by:

- Bayer, Friz and Gatheral, *Pricing under rough volatility*.
- Bennedsen, Lunde and Pakkanen, *Hybrid scheme for Brownian semistationary processes*.
- Bayer, Horvath, Muguruza, Stemper and Tomas, *On deep calibration of (rough) stochastic volatility models*.
- Huge and Savine, *Differential Machine Learning*.
- Amici, Morandotti and Zhang, *Calibrating the Heston model with deep differential networks*.

Read those papers directly when writing the methodology and literature-review sections.

## Calibration-grid numerical safeguard (v1.0.2)

Synthetic parameter recovery uses a fixed ex-ante stability screen for very short-dated far-wing nodes:

`|k| <= max_moneyness_stddev * sqrt(xi0_min * T)`.

The default is four baseline standard deviations.  The full included/excluded grid is exported as `calibration/calibration_grid.csv`.  Eligible nodes that still fail IV inversion because finite Monte Carlo misses a rare OTM payoff are retried deterministically with additional paths up to `surface_max_path_multiplier`.

# Final paper-scale profile (v1.1.0)

The evidence from the standard experiment changed the final design. Fixed-weight DML is now the primary method; adaptive weighting and short-maturity sampling are controlled ablations. The new `final_paper` profile implements the frozen design in `FINAL_PAPER_PROTOCOL.md`.

## One-command final run

```bash
python run_research.py \
  --profile final_paper \
  --root outputs/final_paper \
  --device auto
```

This run is deliberately large and every expensive stage is cached. Re-running the same command reuses completed datasets, reference labels, model checkpoints, truth surfaces, and recovery rows.

## Recommended staged execution

```bash
# 1. Moderate-MC training/validation/test designs
python run_research.py --profile final_paper --root outputs/final_paper --device auto --stage data

# 2. Twenty controlled neural fits: 4 models x 5 seeds
python run_research.py --profile final_paper --root outputs/final_paper --device auto --stage train

# 3. High-precision fixed test repricing + multi-seed/ensemble evaluation
python run_research.py --profile final_paper --root outputs/final_paper --device auto --stage evaluate

# 4. 128-surface inverse recovery, noise robustness, held-out surface tests
python run_research.py --profile final_paper --root outputs/final_paper --device auto --stage recovery

# 5. High-path replicated numerical diagnostics
python run_research.py --profile final_paper --root outputs/final_paper --device auto --stage quality

# 6. Surface-level statistics, plots, LaTeX/CSV tables, final report
python run_research.py --profile final_paper --root outputs/final_paper --device auto --stage report
```

Useful force flags are `--force-data`, `--force-train`, `--force-reference`, and `--force-calibration`. Do not use them casually on the final run because they intentionally discard cached expensive work.

## Main final-paper outputs

- `FINAL_PAPER_REPORT.md`
- `statistics/primary_surface_bootstrap.csv`
- `statistics/parameter_specific_paired_tests.csv`
- `statistics/noise_robustness_surface_bootstrap.csv`
- `statistics/pre_specified_success_criteria.csv`
- `calibration/parameter_recovery_raw.csv`
- `calibration/calibration_reliability.csv`
- `calibration/heldout_grid.csv`
- `quality/reference_label_mc_error_summary.csv`
- `quality/discretization_replicated_summary.csv`
- `evaluation/test_metrics_seed_level.csv`
- `evaluation/test_metrics_seed_summary.csv`
- `evaluation/test_metrics_ensemble.csv`
- `evaluation/paired_bootstrap_rmse_ensemble.csv`
- `paper/tables/*.csv`
- `paper/tables/*.tex`
- `figures/*.png`

The final-paper validation and test designs use the same ex-ante numerical stability domain as the calibration experiment. This avoids allowing the high-precision test re-pricing stage to silently replace low-time-value nodes after outcomes are observed.
