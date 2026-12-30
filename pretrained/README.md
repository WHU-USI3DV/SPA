# SPA checkpoint (O+E)

The O+E inference export retains the filename `sasp_best.pth`. Place it in this
directory. The binary is excluded from Git and must be obtained separately.

- Selected training epoch: index 024 (the 25th epoch), chosen by validation radial RMSE.
- File format: PyTorch dictionary with `state_dict`, `epoch`, and `format`.
- Export: inference-only, 218 tensors exactly matching the research checkpoint.
- Integrity: run `sha256sum -c SHA256SUMS` from this directory.
- Frozen frontend: download DA3METRIC-LARGE separately as described in the root README.

After configuring dataset and DA3 paths, run from the repository root:

```bash
python test.py --config configs/user.json --output test_metrics.json
```
