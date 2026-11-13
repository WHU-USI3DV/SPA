# Paper checkpoint

Place `sasp_best.pth` in this directory. Binary model files are ignored by Git
and are intended for a separate release asset. The local release asset is ready;
its public download URL will be added after publication.

- Selected training epoch: index 024 (the 25th epoch), chosen by validation RMSE.
- File format: PyTorch dictionary with `state_dict`, `epoch`, and `format`.
- Export: inference-only, 218 tensors exactly matching the research checkpoint.
- Integrity: run `sha256sum -c SHA256SUMS` from this directory.
- Frozen frontend: download DA3METRIC-LARGE separately as described in the root README.

After configuring dataset and DA3 paths, run from the repository root:

```bash
python test.py --config configs/user.json --output test_metrics.json
```
