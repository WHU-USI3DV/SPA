from __future__ import annotations
import torch
from torch import nn
from ..geometry import MySlopeGeoHead, MySlopeGeoHeadConfig, MySlopeGeoContractionHeadConfig, crop_full_map, phase4b_confidence_components
from ..slope_geo import DAv3FeatureExtractor, MySlopeGeoDAv3ViTConfig
from ..slope_revision.supported_surface import SupportedSlopeSurface
from .contracts import FrontendResult

class FrozenFrontend(nn.Module):

    def __init__(self, checkpoint, theta_sign=1.0, extractor=None):
        super().__init__()
        self.extractor = extractor if extractor is not None else DAv3FeatureExtractor(MySlopeGeoDAv3ViTConfig(str(checkpoint)))
        self.extractor.requires_grad_(False).eval()
        self.scale_surface = SupportedSlopeSurface(MySlopeGeoHeadConfig(theta_sign=theta_sign))

    def train(self, mode=True):
        super().train(mode)
        self.extractor.eval()
        return self

    @torch.no_grad()
    def forward(self, *, rgb_crop, rgb_full, sonar, K_crop, T_cam_from_sonar, range_max_m, hfov_rad, vfov_rad, crop_box_xyxy):
        hw = tuple(rgb_crop.shape[-2:])
        extracted = self.extractor(rgb_full, crop_box_xyxy, hw)
        relative = crop_full_map(extracted['relative_depth_full'], crop_box_xyxy, hw).clamp_min(1e-06)
        base = self.scale_surface(sonar, range_max_m, hfov_rad, vfov_rad, K_crop, T_cam_from_sonar, hw)
        (scale, valid) = MySlopeGeoHead._scale(base, relative, torch.ones_like(relative), MySlopeGeoHeadConfig())
        confidence = phase4b_confidence_components(rgb_crop, relative, MySlopeGeoContractionHeadConfig())
        d0 = (relative * scale[:, None, None, None]).clamp_min(1e-06)
        return FrontendResult(d0, relative, confidence.existing, confidence.boundary, scale, valid)
