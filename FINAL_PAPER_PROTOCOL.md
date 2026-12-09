# Frozen Final Paper-Scale Protocol

## Primary research question

Does fixed-weight differential supervision improve the accuracy, stability, and robustness of the inverse rough-Bergomi calibration problem relative to an otherwise identical price-only neural surrogate?

## Primary comparison

- Baseline: `nn_uniform`
- Proposed method: `dml_fixed_uniform`
- Primary endpoint: range-normalized parameter recovery error

\[
E_\theta=\left\|\frac{\hat\theta-\theta^*}{\theta_{\max}-\theta_{\min}}\right\|_2,
\quad \theta=(H,\eta,\rho,\xi_0).
\]

Adaptive weighting and short-maturity sampling are secondary ablations, not co-primary hypotheses.

## Frozen experiment matrix

| Component | Specification |
|---|---:|
| Uniform training observations | 16,384 |
| Short-aware training observations | 16,384 |
| Validation observations | 2,048 |
| Independent test observations | 4,096 |
| Training seeds per model | 5 |
| Neural variants | 4 |
| Training-label MC paths | 16,384 |
| Training-label time steps | 64 |
| Reference test paths | 65,536 (node refinement up to 2x) |
| Reference test time steps | 128 |
| Independent recovery surfaces | 128 Sobol truth vectors |
| Calibration starts | 16 common Sobol starts |
| Calibration grid | fixed 30-node ex-ante stable grid |
| Held-out calibration grid | fixed, disjoint grid |
| Noise SD | 0, .001, .0025, .005, .010 |
| Noise repeats | 10 per nonzero level |
| Direct MC subset | 32 preselected surfaces |
| Direct-MC starts | first 4 common starts |
| Discretization cases | 32 |
| Discretization steps | 32, 48, 64, 96, 128 |
| Discretization repeats | 4 matched-seed replications |
| Surface-bootstrap resamples | 10,000 |

## Controlled model design

All neural variants share the same architecture, common scaler, optimizer family, learning-rate schedule, early-stopping rule, training data split, and five training seeds. The primary intended difference is the loss function. The short-aware ablation additionally changes only the maturity-sampling distribution.

## Ex-ante numerical domain screen

Final validation/test and calibration grids exclude nodes outside

\[
|k| \le z_{\max}\sqrt{\xi_{0,\min}T},\qquad z_{\max}=4.
\]

This rule depends only on the parameter box and maturity, not model outcomes. It is used to avoid implied-volatility inversion at numerically meaningless near-zero time value.

## Reference-label design

Training labels use the moderate Monte Carlo budget. Final test labels and synthetic truth surfaces use a higher path/time-step budget and keep the exact X/grid design fixed. Invalid reference nodes are refined by increasing paths rather than being replaced by favorable samples.

## Multi-seed design

Noise-free parameter recovery is run for every training seed. The primary surface-level statistic averages each model's five seed errors within the truth surface before comparing models. Noisy robustness uses a five-seed averaged neural ensemble; repeated noise draws are averaged within each truth surface before inference.

## Independent inferential unit

The independent unit for parameter-recovery inference is the synthetic truth surface, not individual quotes, optimization restarts, training seeds, or repeated noise draws.

The primary paired statistic is

\[
d_s=E_{\theta,s}^{DML}-E_{\theta,s}^{NN}.
\]

Report the mean and median paired difference, 95% paired surface-bootstrap interval, DML surface win rate, relative improvement, and a one-sided paired Wilcoxon test. Parameter-specific secondary tests are Holm-adjusted.

## Pre-specified success criteria

The primary result is considered successful only if:

1. fixed DML reduces mean normalized parameter error by at least 15%; and
2. the 95% paired surface-bootstrap interval for DML minus NN is entirely below zero.

Additional safeguards:

- DML's global IV RMSE may not deteriorate by more than 5% relative to NN;
- the recovery advantage should remain positive at IV-noise SD 0.005;
- the reference label median SE/time-value target is <=2%;
- the reference label p95 SE/time-value target is <=7.5%;
- the near-finest (96 vs 128) discretization RMSE target is <0.002 IV.

Failure of a criterion is reported rather than hidden or used to retune the final experiment.

## Full calibration timing

Forward inference time and full optimization time are reported separately. Full calibration rows store wall-clock seconds, iterations, success flag, boundary-hit flag, and best common-start index.

## Direct Monte Carlo baseline

The direct MC/AAD benchmark is restricted to 32 surfaces selected deterministically before outcomes are generated. Because this baseline is orders of magnitude more expensive, it uses the first four of the common Sobol starts rather than all 16. This is a cost-controlled supplementary benchmark and is not the primary hypothesis test.

## Discretization limitation

The final diagnostic uses high path counts, repeated matched seeds, and 32 parameter configurations. It is not an exact nested Brownian coupling across hybrid-scheme resolutions. Therefore it is reported as an empirical numerical convergence diagnostic, not as a proof of convergence order.

## Real-market validation

The existing market-calibration entry point can be used after the synthetic study. Real data cannot identify true model parameters, so its endpoints should be calibration fit, held-out fit, parameter stability, failure frequency, and runtime rather than parameter-recovery accuracy.
