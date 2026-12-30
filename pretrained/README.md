# SPA checkpoints

Download [v0.2.0](https://github.com/WHU-USI3DV/SPA/releases/tag/v0.2.0) assets
into this directory. Use `spa_o.pth` with `configs/o.json` for the original
benchmark and `spa_oe.pth` with `configs/paper.json` for combined training.
The latter is byte-identical to the earlier `sasp_best.pth` export.

Each checkpoint was selected by validation radial RMSE at epoch index 24.
The export includes `state_dict`, `epoch` and `format`. All 218 parameter
tensors match the respective training checkpoint exactly. Download the frozen
DA3 frontend separately as described in the [README](../README.md).

Run `sha256sum -c --ignore-missing SHA256SUMS` here to check the downloaded files.
