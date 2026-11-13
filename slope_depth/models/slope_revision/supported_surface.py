import torch
from torch import nn
from torch.nn import functional as F
from ..geometry import MySlopeGeoHeadConfig, SlopeSurfaceGenerator
SURFACE_VERSION = 'slope.supported_mass.v1'

def project_surface(ranges, theta, phi, weight, valid, K, T, image_hw=None):
    points_s = SlopeSurfaceGenerator.polar_points(ranges, theta, phi)
    points_c = SlopeSurfaceGenerator.transform(points_s, T)
    (uv, depth, front) = SlopeSurfaceGenerator.project(points_c, K)
    projected = valid & front & torch.isfinite(uv).all(-1) & torch.isfinite(depth) & (depth > 0)
    if image_hw is not None:
        (h, w) = image_hw
        projected &= (uv[..., 0] >= 0) & (uv[..., 0] <= w - 1) & (uv[..., 1] >= 0) & (uv[..., 1] <= h - 1)
    return dict(range=ranges, theta=theta, phi=phi, weight=weight, valid=valid, points_sonar=points_s, points_camera=points_c, projected_uv=uv, projected_depth=depth, projected_valid=projected)

class SupportedSlopeSurface(nn.Module):
    """B from the candidate audit: supported-bin mass, fixed legacy shape mapping.

    Inputs contain no reference depth, mask, RGB, or target. No interpolation
    across empty bins. Repeated ranges at different elevations are intentional.
    """
    VERSION = SURFACE_VERSION

    def __init__(self, config=None):
        super().__init__()
        self.config = config or MySlopeGeoHeadConfig()
        expected = dict(num_surface_points=33, sonar_threshold=0.0, intensity_floor=0.0, intensity_power=0.75, use_peak_sharpness=True, min_log_slope=0.03, max_log_slope=20.0, candidate_definition='slope')
        for (key, value) in expected.items():
            if getattr(self.config, key) != value:
                raise ValueError(f'{SURFACE_VERSION} fixes {key}={value!r}; use another version for changes')

    def forward(self, sonar, range_max_m, hfov_rad, vfov_rad, K_crop, T_cam_from_sonar, image_hw=None):
        if sonar.ndim != 4 or sonar.shape[1] != 1 or (not sonar.is_floating_point()):
            raise ValueError('sonar must be floating [B,1,R,A]')
        if not torch.isfinite(sonar).all() or (sonar < 0).any() or (sonar > 1).any():
            raise ValueError('sonar must be finite and normalized to [0,1]')
        (b, _, h, w) = sonar.shape
        if h < 1 or w < 1:
            raise ValueError('empty sonar grid')

        def scalar(value):
            t = torch.as_tensor(value, device=sonar.device, dtype=sonar.dtype)
            if t.numel() not in (1, b):
                raise ValueError('geometry scalar must be scalar or [B]')
            t = t.reshape(-1).expand(b)
            if not torch.isfinite(t).all() or (t <= 0).any():
                raise ValueError('positive finite geometry required')
            return t
        (rmax, hfov, vfov) = [scalar(v) for v in (range_max_m, hfov_rad, vfov_rad)]
        if K_crop.shape != (b, 3, 3) or T_cam_from_sonar.shape != (b, 4, 4):
            raise ValueError('batched K/T required')
        if not torch.isfinite(K_crop).all() or not torch.isfinite(T_cam_from_sonar).all():
            raise ValueError('finite calibration required')
        intensity = sonar[:, 0].transpose(1, 2)
        ids = torch.arange(h, device=sonar.device).view(1, 1, h)
        ranges = ((ids + 0.5) / h * rmax[:, None, None]).expand_as(intensity)
        support = intensity > 1e-06
        normalized = intensity.pow(0.75)
        local = F.avg_pool1d(intensity.reshape(b * w, 1, h), 5, 1, 2).reshape_as(intensity)
        sharp = ((intensity - local) / (local + 0.05)).clamp(0, 1)
        quality = 0.35 + 0.65 * normalized * (0.35 + 0.65 * sharp)
        cos = normalized.clamp(0.0001, 1 - 0.0001)
        slope = torch.sqrt((cos.reciprocal().square() - 1).clamp_min(0)).clamp(0.03, 20)
        density = (ranges.clamp_min(0.0001) * slope).reciprocal() * quality
        mass = torch.where(support, density, torch.zeros_like(density))
        cumulative = mass.cumsum(-1)
        cdf = cumulative / cumulative[..., -1:].clamp_min(1e-12)
        first = support.long().argmax(-1, keepdim=True)
        last = h - 1 - support.flip(-1).long().argmax(-1, keepdim=True)
        q = torch.linspace(0, 1, 33, device=sonar.device, dtype=sonar.dtype).view(1, 1, 33).expand(b, w, 33)
        index = torch.searchsorted(cdf.contiguous(), q.contiguous(), right=False).clamp_max(h - 1)
        index = index.maximum(first).minimum(last)
        (r, weight) = (ranges.gather(-1, index), normalized.gather(-1, index))
        count = support.sum(-1, keepdim=True)
        valid = (count > 0).expand_as(r).clone()
        center = torch.zeros_like(valid)
        center[..., 16] = True
        valid &= (count != 1) | center
        phi = (0.5 - q) * vfov[:, None, None]
        theta = self.config.theta_sign * ((torch.arange(w, device=sonar.device, dtype=sonar.dtype) + 0.5) / w - 0.5)[None, :, None] * hfov[:, None, None]
        (r, weight, phi) = [torch.where(valid, v, 0) for v in (r, weight, phi)]
        return project_surface(r, theta.expand_as(r), phi, weight, valid, K_crop.to(sonar), T_cam_from_sonar.to(sonar), image_hw)
