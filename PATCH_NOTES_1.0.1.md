# Patch 1.0.1

## Fixed

- Corrected Apple MPS calibration-surface device handling. When float64 Monte Carlo/AAD falls back from MPS to CPU, `mc_surface_iv()` now creates all Monte Carlo tensors on `mc.device` rather than the originally requested MPS device.
- Applied the same resolved-device rule to the optional direct-MC/AAD calibration baseline.
- Added a regression test that requests MPS + float64 and verifies that calibration-surface generation succeeds through the CPU fallback path.

This patch affects execution compatibility only. It does not change the rough-Bergomi model, generated training labels, neural-network architecture, loss definitions, or reported test metrics from completed stages.
