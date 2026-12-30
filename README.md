# SPA · Slope Prior Adjustment

**Physical-Prior-Guided Camera–Sonar Fusion for Underwater Metric Depth Estimation**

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

**The supplied configuration and split lists target O+E → O+E.**
O → O uses a separately trained model. The paper also evaluates 3D surfaces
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

`configs/paper.json` defaults to this relative path. An existing external file can
be used by changing `dav3_checkpoint`. DA3 weights are not included in the source
release; `weights/` is ignored by Git.

### SPA paper checkpoint

The O+E checkpoint is a separate asset. Its original filename is
`sasp_best.pth` for compatibility. Place it in `pretrained/` and verify it with:

```bash
(cd pretrained && sha256sum -c SHA256SUMS)
```

The repository contains the checksum only. Evaluation of the paper checkpoint
requires the separate weights. You can also [train from scratch](#train-from-scratch).
See [checkpoint details](pretrained/README.md). The inference export contains
all 218 original parameter tensors unchanged and omits optimizer states and
machine-specific training metadata. The frozen DA3 weights are required separately.

## Dataset and configuration

Provide the SonarSweep-format dataset separately; images, sonar observations and
ground truth are not included. Copy `configs/paper.json` to `configs/user.json`
and edit `data_root` and `dav3_checkpoint`. `configs/user.json` is ignored by Git.
Paths are relative to the working directory unless absolute.

| Configuration field | Default / purpose |
| --- | --- |
| `data_root` | `data/SonarSweep`, dataset root |
| `dav3_checkpoint` | `weights/da3_metric_large/model.safetensors` |
| `train_split` | `train_mount5000`, 8,146 frames |
| `val_split` | `val_mount5000`, 2,118 frames |
| Fixed test | `test_mount5200_20260922`, 2,622 frames |
| `batch_size`, `workers` | Training batch size and loading workers |

Place the included split lists at the dataset root (replace the destination below
with your configured dataset root):

```bash
cp splits/*.txt data/SonarSweep/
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

## Evaluate the paper checkpoint

With the O+E checkpoint, DA3 weights and dataset in place, run:

```bash
python test.py --config configs/user.json \
  --checkpoint pretrained/sasp_best.pth \
  --split test_mount5200_20260922 --output test_metrics.json
```

`--checkpoint` defaults to `pretrained/sasp_best.pth`; `--device` defaults to
`cuda`. Add `--limit 1` for a short loading check. No training caches are needed for testing.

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

### Generate training supervision

```bash
python prepare_cache.py --config configs/user.json --output cache/paper --device cuda
```

The output directory must be new. Only `train_mount5000` is read. The program
builds finite surface segments, fixed supervision pools and sonar range envelopes:

```text
cache/paper/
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

### Run training

```bash
python train.py --config cache/paper/train_config.json --output runs/paper --device cuda
```

Defaults use 25 epochs, batch size 4, AdamW (learning rate 0.0002, weight decay
0.01), StepLR every 10 epochs with factor 0.1, and gradient clipping at 1.
The first 64 optimizer steps train the outlier branch; subsequent steps optimize
the joint network. The objective is depth MSE + 0.1 shape loss + 0.1 outlier BCE;
during warmup only outlier BCE contributes. The DA3 frontend stays frozen.

Validation radial RMSE in 0.5–4.5 m selects `best.pth`; `last.pth` stores the latest epoch.
The fixed test split does not select checkpoints. Output directories must be new.
The minimal entry points do not provide resuming, experiment queues or ablations.

Evaluate a newly trained checkpoint using:

```bash
python test.py --config cache/paper/train_config.json \
  --checkpoint runs/paper/best.pth --output runs/paper/test_metrics.json
```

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
- `splits/`: the configuration's train, validation and fixed-test lists

## Citation

Hang Xu, Chen Long, Bing Wang, and Zhen Dong.
**Physical-Prior-Guided Camera–Sonar Fusion for Underwater Metric Depth Estimation.** Manuscript.

Software citation metadata is provided in [CITATION.cff](CITATION.cff).

## License and acknowledgements

SPA-authored code is released under the [MIT License](LICENSE).
The included DPT implementation retains ByteDance's Apache-2.0 license and
copyright notice. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and
[LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt). DA3 weights and external datasets
are obtained separately under their respective terms.
