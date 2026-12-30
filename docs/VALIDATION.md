# Validation of the minimal release

Checks performed on 2026-11-13, with PyTorch 2.8.0+cu128 on an RTX 5090:

- Generated training caches from one and two real frames.
- Completed a warmup optimizer step and a post-warmup joint optimizer step.
- Evaluated validation frames and reloaded a saved checkpoint in a separate process.
- Loaded the original paper checkpoint and compared prediction with the research
  implementation on one validation frame. Maximum observed difference across
  repeated comparisons: 4.76837158203125e-7 m (tolerance: 1e-5 m).
- Compared newly generated cache fields with the research cache on one frame.
  Supervision pools and validity flags matched exactly; maximum segment-coordinate
  difference was 8.58306884765625e-6 m, and initial range-query difference was
  1.9073486328125e-6 m. Outlier counts matched; range-envelope differences were
  at floating-point roundoff level.
- Verified all 218 tensors in the inference-only checkpoint export are exactly
  equal to those in the original checkpoint.

These are bounded compatibility checks. Full retraining, full fixed-test evaluation
of the extracted code, and installation in a fresh environment have not been run.
The migration used the existing Python 3.9 environment; the package metadata targets
Python 3.10+. The README's clean-install workflow still needs independent validation.

## Optical-axis evaluation

Replaying the archived O+E predictions through the evaluation loop on CPU
matched all 2,622 frame IDs in the test list. Two frames had empty radial
masks. The remaining 44,459,976 pixels yielded RMSE 0.238970 m, MAE 0.126935 m,
AbsRel 0.052563 and δ₁ 0.964883. This check exercises the metric conversion
and aggregation using stored outputs. It does not rerun the network.

Replaying the O predictions with the same evaluator matched all 1,522 test
IDs and 27,872,715 valid pixels. RMSE was 0.156558 m, MAE 0.093193 m,
AbsRel 0.046202 and δ₁ 0.985882. Both inference exports were checked against
their respective training checkpoints. All 218 tensors matched in each case.

For both configurations, a CPU smoke test generated a one-frame cache, ran
one optimizer step and validation, and evaluated the corresponding inference
export on one test frame. Full retraining was not repeated.
