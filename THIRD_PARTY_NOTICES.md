# Third-party notices

SASP-authored code is distributed under the MIT license in `LICENSE`.
The following incorporated code retains its original license.

## Depth Anything 3 / DPT

- Included file: `slope_depth/models/dpt.py`.
- Copyright (c) 2025 ByteDance Ltd. and/or its affiliates.
- License: Apache License 2.0; full text in `LICENSES/Apache-2.0.txt`.
- Upstream: https://github.com/ByteDance-Seed/Depth-Anything-3
- Reference revision: `41736238f5bced4debf3f2a12375d2466874866d`.
- Source component: `src/depth_anything_3/model/dpt.py`.
- SASP uses the DPT definitions from its research implementation; the release
  extracts the required definitions and reformats them while preserving the
  checkpoint-compatible computation. The original copyright notice is retained.

The DA3 DinoV2 implementation and head utilities are imported from the external
`depth_anything_3` package. They are not vendored here. Their upstream notices
and licenses continue to apply. Other installed dependencies retain their own
licenses; the SASP MIT license does not replace those terms.

## Pretrained models and data

DA3METRIC-LARGE is downloaded separately from
https://huggingface.co/depth-anything/DA3METRIC-LARGE . Follow the model's official
license and attribution information. DA3 weights and dataset files are not
included in the source release. Split files contain relative scene identifiers
only and do not distribute the corresponding images, sonar observations or GT.
