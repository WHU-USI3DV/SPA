from __future__ import annotations
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
import hashlib
import math
from pathlib import Path
from typing import Mapping, Sequence
import torch
from torch import Tensor, nn
import torch.nn.functional as F
from safetensors.torch import load_file
from depth_anything_3.model.dinov2.dinov2 import DinoV2
from .dpt import DPT
from .geometry import MySlopeGeoContractionHeadConfig, MySlopeGeoHead, MySlopeGeoHeadConfig, crop_full_map
EXPERIMENT_PROTOCOL_VERSION = 'slope_geo_phase1_v2'
PHASE4_EXPERIMENT_PROTOCOL_VERSION = 'sonarsweep_phase4_contraction_v1'
DAV3_PREPROCESS_VERSION = 'imagenet_v1'
DAV3_IMAGENET_MEAN = (0.485, 0.456, 0.406)
DAV3_IMAGENET_STD = (0.229, 0.224, 0.225)

@dataclass(frozen=True)
class MySlopeGeoDAv3ViTConfig:
    dav3_checkpoint_path: str
    geo_head_config: MySlopeGeoHeadConfig = field(default_factory=MySlopeGeoHeadConfig)
    geo_head_type: str = 'legacy'
    contraction_head_config: MySlopeGeoContractionHeadConfig = field(default_factory=MySlopeGeoContractionHeadConfig)
    dino_name: str = 'vitl'
    dino_out_layers: tuple[int, ...] = (4, 11, 17, 23)
    dino_dim: int = 1024
    freeze_dino: bool = True
    freeze_dpt: bool = True
    freeze_geo_head: bool = True
    prior_version: str = 'my_slope_geo_head.prior.v2_reorder'
    prior_stem_channels: int = 64
    prior_vit_dim: int = 256
    prior_vit_depth: int = 4
    prior_vit_heads: int = 8
    prior_vit_mlp_ratio: float = 4.0
    prior_downsample: int = 8
    decoder_channels: tuple[int, ...] = (256, 192, 128, 96)
    max_global_log_scale_delta: float = 0.35
    max_local_log_depth_delta: float = 1.25
    min_depth_m: float = 0.001
    max_depth_m: float | None = None
    predict_uncertainty: bool = False
    experiment_protocol_version: str = EXPERIMENT_PROTOCOL_VERSION
    dav3_preprocess_version: str = DAV3_PREPROCESS_VERSION
    candidate_weighting_mode: str = 'explicit'
    attention_mode: str = 'global'
    prior_fusion_mode: str = 'explicit'
    use_adjusted_candidates: bool = True
    use_free_candidate: bool = True
    use_dense_candidate: bool = True
    use_reference_confidence_weight: bool = True

    def __post_init__(self) -> None:
        if not self.dav3_checkpoint_path:
            raise ValueError('dav3_checkpoint_path must not be empty')
        if self.prior_vit_depth < 1 or self.prior_vit_heads < 1:
            raise ValueError('prior_vit_depth and prior_vit_heads must be positive')
        if self.prior_vit_dim <= 0 or self.prior_vit_dim % self.prior_vit_heads:
            raise ValueError('prior_vit_dim must be positive and divisible by prior_vit_heads')
        if self.prior_downsample != 8:
            raise ValueError('the first implementation requires prior_downsample=8')
        if self.prior_stem_channels < 4:
            raise ValueError('prior_stem_channels must be at least 4')
        if self.geo_head_type not in {'legacy', 'contraction_v1'}:
            raise ValueError('geo_head_type must be legacy or contraction_v1')
        if len(self.decoder_channels) != 4 or any((value <= 0 for value in self.decoder_channels)):
            raise ValueError('decoder_channels must contain four positive values')
        if self.max_global_log_scale_delta <= 0 or self.max_local_log_depth_delta <= 0:
            raise ValueError('log-depth residual bounds must be positive')
        if self.min_depth_m <= 0:
            raise ValueError('min_depth_m must be positive')
        if self.max_depth_m is not None and self.max_depth_m <= self.min_depth_m:
            raise ValueError('max_depth_m must be greater than min_depth_m')
        if self.prior_fusion_mode not in {'explicit', 'concat', 'none'}:
            raise ValueError('prior_fusion_mode must be one of: explicit, concat, none')
        expected_protocol = PHASE4_EXPERIMENT_PROTOCOL_VERSION if self.geo_head_type == 'contraction_v1' else EXPERIMENT_PROTOCOL_VERSION
        if self.experiment_protocol_version != expected_protocol:
            raise ValueError(f'experiment_protocol_version must be {expected_protocol!r}')
        if self.dav3_preprocess_version != DAV3_PREPROCESS_VERSION:
            raise ValueError(f'dav3_preprocess_version must be {DAV3_PREPROCESS_VERSION!r}')
        if self.candidate_weighting_mode not in {'explicit', 'valid_only'}:
            raise ValueError('candidate_weighting_mode must be explicit or valid_only')
        if self.attention_mode not in {'global', 'tokenwise'}:
            raise ValueError('attention_mode must be global or tokenwise')

@dataclass(frozen=True)
class DAv3LoadReport:
    checkpoint_path: str
    checkpoint_sha256: str
    backbone_tensor_count: int
    head_tensor_count: int
    ignored_keys: tuple[str, ...]
    backbone_missing_keys: tuple[str, ...]
    backbone_unexpected_keys: tuple[str, ...]
    head_missing_keys: tuple[str, ...]
    head_unexpected_keys: tuple[str, ...]

def sha256_file(path: str | Path, chunk_bytes: int=1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda : stream.read(chunk_bytes), b''):
            digest.update(chunk)
    return digest.hexdigest()

def split_dav3_state_dict(state_dict: Mapping[str, Tensor]) -> tuple[dict[str, Tensor], dict[str, Tensor], tuple[str, ...]]:
    backbone: dict[str, Tensor] = {}
    head: dict[str, Tensor] = {}
    ignored = []
    for (key, value) in state_dict.items():
        if key.startswith('model.backbone.'):
            backbone[key.removeprefix('model.backbone.')] = value
        elif key.startswith('model.head.'):
            head[key.removeprefix('model.head.')] = value
        else:
            ignored.append(key)
    if not backbone:
        raise RuntimeError('DAv3 checkpoint contains no model.backbone.* tensors')
    if not head:
        raise RuntimeError('DAv3 checkpoint contains no model.head.* tensors')
    return (backbone, head, tuple(sorted(ignored)))

def crop_feature_map(feature: Tensor, crop_box_xyxy: Tensor, full_hw: tuple[int, int], crop_hw: tuple[int, int]) -> Tensor:
    """Sample a feature crop using boxes expressed in original full-image pixels."""
    (full_h, full_w) = full_hw
    (crop_h, crop_w) = crop_hw
    (feature_h, feature_w) = feature.shape[-2:]
    scale_h = feature_h / float(full_h)
    scale_w = feature_w / float(full_w)
    boxes = crop_box_xyxy.to(device=feature.device, dtype=feature.dtype)
    boxes = boxes * feature.new_tensor((scale_w, scale_h, scale_w, scale_h))
    target_hw = (max(1, int(round(crop_h * scale_h))), max(1, int(round(crop_w * scale_w))))
    return crop_full_map(feature, boxes, target_hw)

class DAv3FeatureExtractor(nn.Module):
    """Own and load the separable DINOv2 and DPT parts of DAv3."""

    def __init__(self, config: MySlopeGeoDAv3ViTConfig, *, dino: nn.Module | None=None, dpt: nn.Module | None=None, load_pretrained: bool=True) -> None:
        super().__init__()
        self.config = config
        self.dino = dino or DinoV2(name=config.dino_name, out_layers=list(config.dino_out_layers), alt_start=-1, qknorm_start=-1, rope_start=-1, cat_token=False)
        self.dpt = dpt or DPT(dim_in=config.dino_dim)
        self.register_buffer('imagenet_mean', torch.tensor(DAV3_IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer('imagenet_std', torch.tensor(DAV3_IMAGENET_STD).view(1, 3, 1, 1), persistent=False)
        self.load_report: DAv3LoadReport | None = None
        if load_pretrained:
            self.load_pretrained_parts(config.dav3_checkpoint_path)
        self._apply_freeze()

    def _apply_freeze(self) -> None:
        self.dino.requires_grad_(not self.config.freeze_dino)
        self.dpt.requires_grad_(not self.config.freeze_dpt)
        if self.config.freeze_dino:
            self.dino.eval()
        if self.config.freeze_dpt:
            self.dpt.eval()

    def train(self, mode: bool=True):
        super().train(mode)
        self._apply_freeze()
        return self

    def load_pretrained_parts(self, checkpoint_path: str | Path, map_location: str='cpu', strict: bool=True) -> DAv3LoadReport:
        path = Path(checkpoint_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f'DAv3 checkpoint does not exist: {path}')
        state = load_file(str(path), device=str(map_location))
        (backbone, head, ignored) = split_dav3_state_dict(state)
        dino_result = self.dino.load_state_dict(backbone, strict=strict)
        dpt_result = self.dpt.load_state_dict(head, strict=strict)
        report = DAv3LoadReport(checkpoint_path=str(path), checkpoint_sha256=sha256_file(path), backbone_tensor_count=len(backbone), head_tensor_count=len(head), ignored_keys=ignored, backbone_missing_keys=tuple(dino_result.missing_keys), backbone_unexpected_keys=tuple(dino_result.unexpected_keys), head_missing_keys=tuple(dpt_result.missing_keys), head_unexpected_keys=tuple(dpt_result.unexpected_keys))
        self.load_report = report
        return report

    @staticmethod
    def resize_to_multiple_of_14(image: Tensor) -> Tensor:
        (height, width) = image.shape[-2:]
        target = (math.ceil(height / 14) * 14, math.ceil(width / 14) * 14)
        if target == (height, width):
            return image
        return F.interpolate(image, size=target, mode='bilinear', align_corners=False)

    def normalize_for_dino(self, rgb_01: Tensor) -> Tensor:
        mean = self.imagenet_mean.to(device=rgb_01.device, dtype=rgb_01.dtype)
        std = self.imagenet_std.to(device=rgb_01.device, dtype=rgb_01.dtype)
        return (rgb_01 - mean) / std

    @staticmethod
    def _normalize_depth(depth: Tensor) -> Tensor:
        if depth.ndim == 3:
            return depth.unsqueeze(1)
        if depth.ndim == 4 and depth.shape[1] == 1:
            return depth
        if depth.ndim == 5 and depth.shape[1:3] == (1, 1):
            return depth[:, 0]
        raise ValueError(f'unexpected DPT depth shape: {tuple(depth.shape)}')

    def forward(self, rgb_full: Tensor, crop_box_xyxy: Tensor, crop_hw: tuple[int, int]) -> dict[str, Tensor | tuple[Tensor, ...]]:
        if rgb_full.ndim != 4 or rgb_full.shape[1] != 3:
            raise ValueError('rgb_full must be [B,3,H,W]')
        full_hw = tuple(rgb_full.shape[-2:])
        resized = self.resize_to_multiple_of_14(rgb_full)
        dino_input = self.normalize_for_dino(resized)
        (height, width) = dino_input.shape[-2:]
        dino_context = torch.no_grad() if self.config.freeze_dino else nullcontext()
        with dino_context:
            (features, _) = self.dino(dino_input.unsqueeze(1))
        dpt_context = torch.no_grad() if self.config.freeze_dpt else nullcontext()
        with dpt_context:
            (output, finest, pyramid) = self.dpt(features, height, width, patch_start_idx=0)
        depth = self._normalize_depth(output.depth)
        depth_full = F.interpolate(depth, size=full_hw, mode='bilinear', align_corners=False)
        finest_crop = crop_feature_map(finest, crop_box_xyxy, full_hw, crop_hw)
        pyramid_crops = tuple((crop_feature_map(item, crop_box_xyxy, full_hw, crop_hw) for item in pyramid if item is not None))
        if len(pyramid_crops) != 4:
            raise RuntimeError(f'DPT must return four pyramid features, got {len(pyramid_crops)}')
        pyramid_crops = tuple(sorted(pyramid_crops, key=lambda item: item.shape[-2] * item.shape[-1]))
        return {'relative_depth_full': depth_full, 'finest_crop': finest_crop, 'pyramid_crop': pyramid_crops}
