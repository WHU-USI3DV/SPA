# SPA · Slope Prior Adjustment

**Physical-Prior-Guided Camera–Sonar Fusion for Underwater Metric Depth Estimation** · [arXiv](https://arxiv.org/abs/2612.48226)

Hang Xu, Chen Long, Bing Wang, and Zhen Dong

A forward-looking sonar measures range and bearing but leaves elevation
ambiguous. SPA uses the relationship between echo intensity and local surface
slope to initialize elevation hypotheses. Visual structure from a frozen
Depth Anything 3 model guides angle refinement and echo selection. The
refined projections preserve measured ranges and provide metric anchors
for dense depth recovery in the shared field of view.

## Paper results

| Training → test | RMSE (m) ↓ | MAE (m) ↓ | AbsRel ↓ | δ₁ ↑ |
| --- | ---: | ---: | ---: | ---: |
| O → O | 0.1566 | 0.0932 | 0.0462 | 0.9859 |
| O+E → O+E | 0.2390 | 0.1269 | 0.0526 | 0.9649 |

O denotes the original SonarSweep dataset. E adds four simulated scenes,
including tests on unseen UW-Harbor and remounted sonar configurations.
The remounted subset shares camera poses with the combined training set.

**O → O is the main benchmark and the default configuration.**
Use `configs/o.json` for O and `configs/paper.json` for O+E. Each configuration
specifies the training, validation and test splits, outlier prior and checkpoint.
The paper also evaluates 3D surfaces
and zero-shot transfer to real underwater observations on UMDD. The scripts
here cover training-cache generation, training and simulated depth evaluation.
Internal module names are retained for checkpoint compatibility.

## Installation

Install a CUDA-compatible PyTorch build for your GPU. The migration was tested with
PyTorch 2.8.0+cu128 on an RTX 5090. Project metadata targets Python 3.10 or newer.
Install the Python dependencies from this repository root:

```bash
pip install -r requirements.txt
```

The frozen frontend imports DinoV2 and head utilities from Depth Anything 3.
Install the revision used by the implementation in a sibling directory:

```bash
git clone https://github.com/ByteDance-Seed/Depth-Anything-3.git ../Depth-Anything-3
git -C ../Depth-Anything-3 checkout 41736238f5bced4debf3f2a12375d2466874866d
pip install -e ../Depth-Anything-3
```

Run the commands below from the SPA repository root. Installation into a fresh
environment has not yet been validated; see [validation notes](docs/VALIDATION.md).

## Pretrained weights

### DA3 frontend

DA3 weights are downloaded separately from the official
[DA3METRIC-LARGE model repository](https://huggingface.co/depth-anything/DA3METRIC-LARGE).

```bash
mkdir -p weights/da3_metric_large
curl -L --fail --retry 3 \
  https://huggingface.co/depth-anything/DA3METRIC-LARGE/resolve/main/model.safetensors \
  -o weights/da3_metric_large/model.safetensors
sha256sum weights/da3_metric_large/model.safetensors
```

The paper frontend checksum is:

```text
bbea5b0b3ee389849cffa7ddae89de064a90abd2b055fc5aa99aac68db324776
```

Each configuration defaults to this relative path. An existing external file can
be used by changing `dav3_checkpoint`. DA3 weights are not included in the source
release; `weights/` is ignored by Git.

### SPA checkpoints

Download the checkpoint for your protocol from [Release v0.2.0](https://github.com/WHU-USI3DV/SPA/releases/tag/v0.2.0)
and save it to `pretrained/`. Both models require the separate DA3 weights above.

| Protocol | Download | Configuration | Train / validation / test frames |
| --- | --- | --- | --- |
| **O → O** | [spa_o.pth](https://github.com/WHU-USI3DV/SPA/releases/download/v0.2.0/spa_o.pth) | `configs/o.json` | 4,646 / 1,518 / 1,522 |
| O+E → O+E | [spa_oe.pth](https://github.com/WHU-USI3DV/SPA/releases/download/v0.2.0/spa_oe.pth) | `configs/paper.json` | 8,146 / 2,118 / 2,622 |

Verify downloaded files with `(cd pretrained && sha256sum -c --ignore-missing SHA256SUMS)`.
See [checkpoint details](pretrained/README.md).

## Dataset and configuration

**Original dataset (O)** uses the SonarSweep data and its original splits.
The main experiment requires only O.

**Additional scenes (E)** · Download link pending. <!-- [Download E](E_DATASET_URL) -->
The combined experiment requires both O and E.

Set `data_root` and `dav3_checkpoint` in your chosen configuration if you use
different paths. Relative paths start at the repository root. The default
dataset root is `data/SonarSweep`. Place the corresponding lists there after
checking any existing files for differences.

```bash
# O
cp -n splits/{train_60,val_20,test_20}.txt data/SonarSweep/
# O+E
cp -n splits/{train_mount5000,val_mount5000,test_mount5200_20260922}.txt data/SonarSweep/
```

Each line is a scene directory relative to `data_root`. Each scene contains:

```text
cropped_cam_right.png
cam_right.png
enhanced_gray_cam_right.png
sonar_rect_denoise.png
cropped_depth_right.npy
cropped_cam_intrinsic.txt
cam_intrinsic.txt
T_camright2sonar.txt
sonar_intrinsic.txt
```

The loader uses cropped RGB at 68 x 368 and full RGB at 480 x 640. GT is camera
radial depth in meters. The validity mask excludes four rows at the top/bottom
and twenty columns at the left/right. Vertical sonar FOV is 12 degrees;
`sonar_intrinsic.txt` supplies range maximum at index 0 and horizontal FOV in
degrees at index 3. The dataset file `T_camright2sonar.txt` is passed to
`T_cam_from_sonar` using the original dataset convention; new datasets must supply
the sonar-to-camera transformation expected by the projection code.

GT depth and validity masks are used for supervision and evaluation, outside the
model's prediction inputs. The model receives RGB, sonar, camera intrinsics,
extrinsics, range/FOV and crop coordinates.

## Evaluate the paper checkpoints

```bash
# Main benchmark (O → O)
python test.py --config configs/o.json --output test_o.json

# Combined experiment (O+E → O+E)
python test.py --config configs/paper.json --output test_oe.json
```

Use `--checkpoint` or `--split` to override the configuration. The default
device is CUDA. Add `--limit 1` for a short loading check. No training caches are needed for testing.

The default `--depth-axis z` computes errors along the camera optical axis.
First, the dataset mask is intersected with the inclusive **radial** ground-truth
range of 0.5–4.5 m. For each pixel, both radial distances are multiplied by
the z component of the unit camera ray derived from that frame’s cropped
intrinsics. Metrics are pooled over valid pixels. Use `--depth-axis radial`
for the original radial evaluation (O+E RMSE 0.2492 m, MAE 0.1325 m).

The JSON records the depth convention, frame and pixel counts, partial-run
flag, RMSE, MAE, AbsRel, δ₁–δ₃, absolute-error P90 and bad-pixel percentages
at 0.10 and 0.20 m. Two of the 2,622 O+E frames have no pixels in the mask.
They count toward the frame total and contribute no errors. The complete
split contains 44,459,976 valid pixels. Nonfinite predictions and splits
with no valid pixels raise errors.

## Train from scratch

Run the commands for your chosen protocol. Each cache is generated only
from its training list. Keep the cache and run directories separate.

### O → O (main benchmark)

```bash
python prepare_cache.py --config configs/o.json --output cache/o --device cuda
python train.py --config cache/o/train_config.json --output runs/o --device cuda
python test.py --config cache/o/train_config.json --checkpoint runs/o/best.pth --output runs/o/test_metrics.json
```

### O+E → O+E

```bash
python prepare_cache.py --config configs/paper.json --output cache/oe --device cuda
python train.py --config cache/oe/train_config.json --output runs/oe --device cuda
python test.py --config cache/oe/train_config.json --checkpoint runs/oe/best.pth --output runs/oe/test_metrics.json
```

### Training details

The cache generator builds finite surface segments, supervision pools and sonar
range envelopes. The O cache has the following layout.

```text
cache/o/
  rule/manifest.json
  rule/frames/*.npz
  outlier/manifest.json
  outlier/frames/*.npz
  train_config.json
```

The generated configuration stores resolved manifest paths and SHA256 hashes.
Training verifies payload hashes, per-frame source/GT identity, frontend identity
and geometry settings. Generate candidates on the device type used for training;
CPU/GPU differences affect byte-level identities. Surface construction runs on CPU.
The generator hashes the DA3 file but does not run its network. Regenerate caches
when changing input data, calibration or geometry/supervision settings. If moving
the cache, update manifest paths in `train_config.json`.

Defaults use 25 epochs, batch size 4, AdamW (learning rate 0.0002, weight decay
0.01), StepLR every 10 epochs with factor 0.1, and gradient clipping at 1.
The first 64 optimizer steps train the outlier branch; subsequent steps optimize
the joint network. The objective is depth MSE + 0.1 shape loss + 0.1 outlier BCE;
during warmup only outlier BCE contributes. The DA3 frontend stays frozen.

Validation radial RMSE in 0.5–4.5 m selects `best.pth`; `last.pth` stores the latest epoch.
The fixed test split does not select checkpoints. Output directories must be new.
The minimal entry points do not provide resuming, experiment queues or ablations.

For a smoke check, add `--limit 1` to cache generation, training and testing, and
`--epochs 1` to training. A partial cache cannot cover the full training split.
`--start-step 64` is a diagnostic option to exercise post-warmup gradients; omit
it during actual training. Smoke checkpoints are labeled in their payloads.

## Code layout

- `prepare_cache.py`: training data to supervision caches
- `train.py`, `test.py`: training and depth evaluation
- `runtime.py`: data loading, prediction, checkpoint loading and metrics
- `supervision.py`: training-only cache reader
- `slope_depth/models/phase10c_v6r6b/`: paper model and network entry point
- `slope_depth/models/phase9g/`: frozen frontend, geometry and completion
- `slope_depth/engine/`: losses and supervision geometry
- `splits/`: train, validation and fixed-test lists for both protocols

## Citation

Hang Xu, Chen Long, Bing Wang, and Zhen Dong.
**Physical-Prior-Guided Camera–Sonar Fusion for Underwater Metric Depth Estimation.** [arXiv:2612.48226](https://arxiv.org/abs/2612.48226).

Software citation metadata is provided in [CITATION.cff](CITATION.cff).

## License and acknowledgements

SPA-authored code is released under the [MIT License](LICENSE).
The included DPT implementation retains ByteDance's Apache-2.0 license and
copyright notice. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and
[LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt). DA3 weights and external datasets
are obtained separately under their respective terms.
