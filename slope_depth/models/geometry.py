from dataclasses import dataclass
import math
from typing import Optional, Sequence, Tuple
import torch
from torch import Tensor, nn
import torch.nn.functional as F

@dataclass(frozen=True)
class Phase4BConfidenceComponents:
    existing: Tensor
    appearance: Tensor
    far: Tensor
    low_texture: Tensor
    blue_green: Tensor
    boundary: Tensor
    gray: Tensor

def phase4b_confidence_components(rgb: Tensor, relative: Tensor, config, *, appearance_temperature: float=0.25):
    """Canonical Phase4B confidence formula, independent of Phase7 modules."""
    gray = 0.299 * rgb[:, 0:1] + 0.587 * rgb[:, 1:2] + 0.114 * rgb[:, 2:3]
    (gx, gy, _) = sobel_gradient(gray)
    gradient = gx.abs() + gy.abs()
    value = int(round(min(rgb.shape[-2:]) * config.gradient_window_ratio))
    value = min(max(value, config.gradient_window_min), config.gradient_window_max)
    if value % 2 == 0:
        value = value + 1 if value < config.gradient_window_max else value - 1
    aggregated = F.avg_pool2d(gradient, value, stride=1, padding=value // 2)
    valid = torch.isfinite(relative) & (relative > 0)
    safe = torch.where(valid, relative, torch.zeros_like(relative))
    count = valid.to(relative.dtype).sum((-2, -1), keepdim=True)
    mean_relative = safe.sum((-2, -1), keepdim=True) / count.clamp_min(1.0)
    far = torch.where(valid, relative / (mean_relative + config.epsilon), torch.zeros_like(relative))
    low_texture = torch.exp(-aggregated / config.tau_g)
    denominator = rgb.sum(1, keepdim=True) + config.epsilon
    blue_green = ((rgb[:, 1:2] + rgb[:, 2:3]) / 2 - rgb[:, 0:1]).clamp_min(0) / denominator
    existing = torch.exp(-(far * low_texture * blue_green) / config.T_bg).clamp(0, 1)
    appearance = torch.exp(-(low_texture * blue_green) / appearance_temperature).clamp(0, 1)
    return Phase4BConfidenceComponents(existing, appearance, far, low_texture, blue_green, aggregated > config.boundary_gradient_threshold, gray)

@dataclass(frozen=True)
class MySlopeGeoHeadConfig:
    num_surface_points: int = 33
    sonar_threshold: float = 0.0
    vertical_fov_deg: float = 12.0
    theta_sign: float = 1.0
    intensity_floor: float = 0.0
    intensity_power: float = 0.75
    use_peak_sharpness: bool = True
    min_log_slope: float = 0.03
    max_log_slope: float = 20.0
    huber_beta: float = 0.1
    dav3_conf_min: float = 0.2
    lambda_id: float = 0.005
    lambda_space: float = 0.05
    phi_state_eta: float = 0.5
    learnable_dav3_adjust_strength: bool = False
    phi_state_eta_min: float = 0.0
    phi_state_eta_max: float = 1.0
    phi_state_offsets: Tuple[float, ...] = (-2.0, -1.0, 0.0, 1.0, 2.0)
    transition_min_spacing: float = 0.5
    transition_max_spacing: float = 1.5
    sigma_gray: float = 0.15
    sigma_depth: float = 0.25
    kernel_height: int = 13
    kernel_width: int = 7
    gray_edge_threshold: float = 0.35
    dav3_edge_threshold: float = 0.5
    expansion_gray_gate: float = 0.35
    expansion_depth_gate: float = 0.5
    learnable_prior_weights: bool = False
    tau_g: float = 0.35
    k_bg: float = 8.0
    tau_bg: float = 0.05
    tau_A: float = 0.15
    eta_bg: float = 0.5
    b_h: float = -3.0
    alpha_d: float = 1.5
    alpha_ds: float = 1.0
    alpha_dc: float = 1.0
    alpha_dsc: float = 1.5
    eta_edge: float = 0.2
    w_rgb: float = 0.5
    w_d: float = 0.5
    alpha_xy: float = 1.0
    alpha_edge: float = 1.0
    lambda_rel: float = 1.0
    lambda_color: float = 0.5
    softmax_temperature: float = 1.0
    sigma_u_near: float = 2.0
    sigma_u_far: float = 4.0
    sigma_v_near: float = 4.0
    sigma_v_far: float = 8.0
    max_window_height: int = 17
    max_window_width: int = 9
    expansion_topk: int = 16
    max_window: Tuple[int, int] = (17, 9)
    K: int = 16
    range_near_m: float = 0.5
    range_far_m: float = 5.0
    n_sat: float = 4.0
    tau_E: float = 1.0
    tau_q: float = 0.1
    gap_floor: float = 0.1
    max_state_jump: int = 1
    drop_weight_threshold: float = 0.0
    min_survivors: int = 3
    resample_strength_mix: float = 0.5
    resample_weight_power: float = 0.5
    swap_passes: int = 32
    swap_margin: float = 0.005
    rank_penalty: float = 0.0
    enable_dav3_reorder: bool = True
    candidate_definition: str = 'slope'

    def __post_init__(self) -> None:
        if self.candidate_definition not in {'slope', 'segment_peak', 'minmax_linear'}:
            raise ValueError('candidate_definition must be slope, segment_peak, or minmax_linear')

@dataclass(frozen=True)
class MySlopeGeoContractionHeadConfig:
    """Frozen parameters for the Phase4 contracted geometry head."""
    num_surface_points: int = 33
    theta_sign: float = 1.0
    sonar_threshold: float = 0.0
    gradient_window_ratio: float = 0.08
    gradient_window_min: int = 9
    gradient_window_max: int = 31
    tau_g: float = 0.15
    T_bg: float = 0.5
    boundary_gradient_threshold: float = 0.35
    eta: float = 0.2
    c0: float = 0.5
    epsilon: float = 1e-06
    expand_mode: str = 'boundary_aware'
    include_validity_masks: bool = True
    mlp_hidden_dims: Tuple[int, ...] = (96, 192, 192)
    mlp_output_channels: int = 128
    blocked_input_channels: Tuple[str, ...] = ()
    kernel_height: int = 13
    kernel_width: int = 7
    candidate_definition: str = 'slope'
    sigma_gray: float = 0.15
    sigma_depth: float = 0.25
    expansion_gray_gate: float = 0.35
    expansion_depth_gate: float = 0.5

    def __post_init__(self) -> None:
        allowed = {'dav3_weight', 'sparse_slope_weight', 'expanded_slope_depth_n', 'expanded_slope_weight', 'expanded_slope_valid'}
        blocked = tuple(self.blocked_input_channels)
        if len(set(blocked)) != len(blocked) or set(blocked) - allowed:
            raise ValueError('blocked_input_channels must be unique confidence/expanded channel names')
        object.__setattr__(self, 'blocked_input_channels', blocked)
        object.__setattr__(self, 'mlp_hidden_dims', tuple(self.mlp_hidden_dims))
        for (name, value) in vars(self).items():
            if isinstance(value, (int, float)) and (not math.isfinite(value)):
                raise ValueError(f'{name} must be finite')
        integer_fields = ('num_surface_points', 'gradient_window_min', 'gradient_window_max', 'kernel_height', 'kernel_width', 'mlp_output_channels')
        if any((type(getattr(self, name)) is not int for name in integer_fields)):
            raise ValueError('channel counts, surface points and window sizes must be integers')
        if any((type(value) is not int for value in self.mlp_hidden_dims)):
            raise ValueError('MLP widths must be integers')
        if self.num_surface_points < 1:
            raise ValueError('num_surface_points must be positive')
        if self.gradient_window_ratio <= 0:
            raise ValueError('gradient_window_ratio must be positive')
        if self.gradient_window_min < 1 or self.gradient_window_max < self.gradient_window_min:
            raise ValueError('invalid gradient window bounds')
        if self.gradient_window_min % 2 == 0 or self.gradient_window_max % 2 == 0:
            raise ValueError('gradient window bounds must be odd')
        if min(self.tau_g, self.T_bg, self.boundary_gradient_threshold, self.epsilon) <= 0:
            raise ValueError('gradient/background scales must be positive')
        if not 0 <= self.c0 <= 1 or not 0 <= self.eta <= 1:
            raise ValueError('c0 and eta must lie in [0, 1]')
        if self.expand_mode not in {'none', 'boundary_aware'}:
            raise ValueError('expand_mode must be none or boundary_aware')
        if not self.include_validity_masks:
            raise ValueError('Phase4 requires validity masks in the MLP input')
        if len(self.mlp_hidden_dims) < 2 or any((value <= 0 for value in self.mlp_hidden_dims)):
            raise ValueError('mlp_hidden_dims must contain at least two positive widths')
        if self.mlp_output_channels != 128:
            raise ValueError('Phase4 contraction output must have 128 channels')
        for name in ('kernel_height', 'kernel_width'):
            value = int(getattr(self, name))
            if value < 1 or value % 2 == 0:
                raise ValueError(f'{name} must be a positive odd integer')
        if min(self.sigma_gray, self.sigma_depth, self.expansion_gray_gate, self.expansion_depth_gate) <= 0:
            raise ValueError('expansion scales and gates must be positive')

def _validate_image(x: Tensor, name: str, channels: int=1) -> None:
    if not isinstance(x, Tensor) or x.ndim != 4 or x.size(1) != channels:
        raise ValueError(f"{name} must be [B,{channels},H,W], got {getattr(x, 'shape', None)}")
    if not x.is_floating_point():
        raise ValueError(f'{name} must use a floating dtype')

def crop_full_map(full: Tensor, crop_box_xyxy: Tensor, output_hw: Tuple[int, int]) -> Tensor:
    """Crop per-batch full-image maps using exact pixel-centre coordinates."""
    if full.ndim != 4 or crop_box_xyxy.ndim != 2 or crop_box_xyxy.shape[1] != 4:
        raise ValueError('full map and crop boxes have invalid shapes')
    (b, _, hf, wf) = full.shape
    if crop_box_xyxy.shape[0] != b:
        raise ValueError('crop boxes must have the same batch size')
    (h, w) = output_hw
    boxes = crop_box_xyxy.to(device=full.device, dtype=full.dtype)
    (x1, y1, x2, y2) = boxes.unbind(-1)
    yy = (torch.arange(h, device=full.device, dtype=full.dtype) + 0.5)[None, :, None]
    xx = (torch.arange(w, device=full.device, dtype=full.dtype) + 0.5)[None, None, :]
    src_x = x1[:, None, None] + xx * (x2 - x1)[:, None, None] / float(w) - 0.5
    src_y = y1[:, None, None] + yy * (y2 - y1)[:, None, None] / float(h) - 0.5
    gx = 2.0 * (src_x + 0.5) / float(wf) - 1.0
    gy = 2.0 * (src_y + 0.5) / float(hf) - 1.0
    grid = torch.stack((gx.expand(b, h, w), gy.expand(b, h, w)), dim=-1)
    return F.grid_sample(full, grid, mode='bilinear', padding_mode='zeros', align_corners=False)

def sobel_gradient(gray: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
    """Return fixed-scale Sobel derivatives and magnitude for one-channel input."""
    _validate_image(gray, 'gray')
    kernel_x = gray.new_tensor(((-1.0, 0.0, 1.0), (-2.0, 0.0, 2.0), (-1.0, 0.0, 1.0))) / 8.0
    kernel_y = kernel_x.transpose(0, 1)
    padded = F.pad(gray, (1, 1, 1, 1), mode='replicate')
    gx = F.conv2d(padded, kernel_x.view(1, 1, 3, 3))
    gy = F.conv2d(padded, kernel_y.view(1, 1, 3, 3))
    magnitude = torch.sqrt(gx.square() + gy.square() + 1e-12)
    return (gx, gy, magnitude)

def _sample_map(image: Tensor, u: Tensor, v: Tensor) -> Tensor:
    (b, c, h, w) = image.shape
    gx = 2.0 * (u + 0.5) / float(w) - 1.0
    gy = 2.0 * (v + 0.5) / float(h) - 1.0
    grid = torch.stack((gx, gy), dim=-1).view(b, 1, -1, 2)
    return F.grid_sample(image, grid, mode='bilinear', padding_mode='zeros', align_corners=False).view(b, c, -1)

class SlopeSurfaceGenerator(nn.Module):

    @staticmethod
    def polar_points(r: Tensor, theta: Tensor, phi: Tensor) -> Tensor:
        return torch.stack((r * torch.cos(phi) * torch.sin(theta), r * torch.sin(phi), r * torch.cos(phi) * torch.cos(theta)), -1)

    @staticmethod
    def transform(points: Tensor, T: Tensor) -> Tensor:
        ones = torch.ones_like(points[..., :1])
        vec = torch.cat((points, ones), -1)
        mat = T.transpose(-1, -2)
        while mat.ndim < vec.ndim:
            mat = mat.unsqueeze(1)
        return torch.matmul(vec, mat)[..., :3]

    @staticmethod
    def project(points: Tensor, K: Tensor):
        (x, y, z) = points.unbind(-1)
        front = z > 0
        zz = z.clamp_min(1e-06)
        tail = (1,) * (x.ndim - 1)
        fx = K[:, 0, 0].view(-1, *tail)
        fy = K[:, 1, 1].view(-1, *tail)
        cx = K[:, 0, 2].view(-1, *tail)
        cy = K[:, 1, 2].view(-1, *tail)
        u = fx * x / zz + cx
        v = fy * y / zz + cy
        depth = torch.linalg.vector_norm(points, dim=-1)
        return (torch.stack((u, v), -1), depth, front)

class BoundaryAwareSparseExpander(nn.Module):

    def __init__(self, config: MySlopeGeoHeadConfig):
        super().__init__()
        self.config = config

    def forward(self, sparse_depth: Tensor, sparse_valid: Tensor, sparse_conf: Tensor, sparse_id: Tensor, sparse_range: Tensor, sparse_phi: Tensor, gray: Tensor, scaled_depth: Tensor, dav3_conf: Tensor, boundary: Tensor):
        (b, _, h, w) = sparse_depth.shape
        (kh, kw) = (int(self.config.kernel_height), int(self.config.kernel_width))
        if kh % 2 == 0 or kw % 2 == 0:
            raise ValueError('expansion kernel dimensions must be odd')
        k = kh * kw
        (oy, ox) = torch.meshgrid(torch.arange(kh, device=gray.device) - kh // 2, torch.arange(kw, device=gray.device) - kw // 2, indexing='ij')
        support = ((oy / max(kh / 2, 1)) ** 2 + (ox / max(kw / 2, 1)) ** 2 <= 1).to(gray.dtype).reshape(1, k, 1, 1)
        spatial = torch.exp(-((oy / max(kh / 2, 1)).square() + (ox / max(kw / 2, 1)).square()) / 2).reshape(1, k, 1, 1)
        support_distance = torch.sqrt((oy / max(kh / 2, 1)).square() + (ox / max(kw / 2, 1)).square()).reshape(1, k, 1, 1)

        def unfold(x):
            return F.unfold(x, (kh, kw), padding=(kh // 2, kw // 2)).view(b, -1, k, h, w)
        src_d = unfold(sparse_depth).squeeze(1)
        src_v = unfold(sparse_valid.float()).squeeze(1) > 0.5
        src_c = unfold(sparse_conf).squeeze(1)
        src_id = unfold(sparse_id.float()).squeeze(1).long()
        src_r = unfold(sparse_range).squeeze(1)
        src_p = unfold(sparse_phi).squeeze(1)
        center_gray = gray[:, 0].unsqueeze(1)
        src_gray = unfold(gray).squeeze(1)
        src_dav_valid = unfold((dav3_conf > 1e-06).float()).squeeze(1) > 0.5
        valid_target = dav3_conf > 1e-06
        gray_diff = (src_gray - center_gray).abs()
        depth_diff = (torch.log(src_d.clamp_min(1e-06)) - torch.log(scaled_depth[:, 0].unsqueeze(1).clamp_min(1e-06))).abs()
        affinity = src_c * spatial * torch.exp(-gray_diff / self.config.sigma_gray) * torch.exp(-depth_diff / self.config.sigma_depth)
        ok = src_v & src_dav_valid & (support > 0) & (gray_diff <= self.config.expansion_gray_gate) & (depth_diff <= self.config.expansion_depth_gate)
        boundary_target = boundary[:, 0].unsqueeze(1)
        sparse_target = sparse_valid[:, 0].unsqueeze(1)
        ok = ok & ~(boundary_target & ~sparse_target)
        affinity = torch.where(ok, affinity, torch.full_like(affinity, -float('inf')))
        (best_aff, best_idx) = affinity.max(dim=1)
        best_valid = torch.isfinite(best_aff) & valid_target.squeeze(1)
        chosen_id = src_id.gather(1, best_idx.unsqueeze(1)).squeeze(1)
        chosen_d = src_d.gather(1, best_idx.unsqueeze(1)).squeeze(1)
        chosen_r = src_r.gather(1, best_idx.unsqueeze(1)).squeeze(1)
        chosen_p = src_p.gather(1, best_idx.unsqueeze(1)).squeeze(1)
        chosen_c = src_c.gather(1, best_idx.unsqueeze(1)).squeeze(1)
        chosen_dist = support_distance.expand(b, -1, h, w).gather(1, best_idx.unsqueeze(1)).squeeze(1)
        out_valid = best_valid.unsqueeze(1) | sparse_valid
        out_depth = torch.where(sparse_valid, sparse_depth, torch.where(best_valid.unsqueeze(1), chosen_d.unsqueeze(1), torch.zeros_like(sparse_depth)))
        out_conf = torch.where(sparse_valid, sparse_conf, torch.where(best_valid.unsqueeze(1), chosen_c.unsqueeze(1), torch.zeros_like(sparse_conf)))
        out_id = torch.where(sparse_valid, sparse_id, torch.where(best_valid.unsqueeze(1), chosen_id.unsqueeze(1), torch.full_like(sparse_id, -1)))
        out_range = torch.where(sparse_valid, sparse_range, torch.where(best_valid.unsqueeze(1), chosen_r.unsqueeze(1), torch.zeros_like(sparse_range)))
        out_phi = torch.where(sparse_valid, sparse_phi, torch.where(best_valid.unsqueeze(1), chosen_p.unsqueeze(1), torch.zeros_like(sparse_phi)))
        return {'depth': out_depth, 'valid': out_valid, 'confidence': out_conf, 'source_id': out_id, 'source_range': out_range, 'source_phi': out_phi, 'support_distance': torch.where(out_valid, torch.where(sparse_valid[:, 0], torch.zeros_like(chosen_dist), chosen_dist).unsqueeze(1), torch.zeros_like(sparse_depth)), 'affinity': torch.where(best_valid.unsqueeze(1), best_aff.unsqueeze(1), torch.zeros_like(sparse_depth)), 'expansion_only_mask': best_valid.unsqueeze(1) & ~sparse_valid}

def winner_splat(uv: Tensor, depth: Tensor, weight: Tensor, valid: Tensor, source_id: Tensor, source_range: Tensor, source_phi: Tensor, hw: Tuple[int, int], source_confidence: Optional[Tensor]=None):
    (b, p, _) = uv.shape
    (h, w) = hw
    (device, dtype) = (uv.device, uv.dtype)
    (u, v) = uv.unbind(-1)
    (u0, v0) = (torch.floor(u), torch.floor(v))
    (du, dv) = (u - u0, v - v0)
    bw = torch.stack(((1 - dv) * (1 - du), dv * (1 - du), (1 - dv) * du, dv * du), -1)
    rows = v0.long().unsqueeze(-1) + torch.tensor([0, 1, 0, 1], device=device)
    cols = u0.long().unsqueeze(-1) + torch.tensor([0, 0, 1, 1], device=device)
    ok = valid.unsqueeze(-1) & (rows >= 0) & (rows < h) & (cols >= 0) & (cols < w)
    index = (rows.clamp(0, h - 1) * w + cols.clamp(0, w - 1)).view(b, -1)
    contrib = (weight.unsqueeze(-1) * bw * ok.to(dtype)).view(b, -1)
    sid = source_id.unsqueeze(-1).expand(-1, -1, 4).reshape(b, -1)
    dep = depth.unsqueeze(-1).expand(-1, -1, 4).reshape(b, -1)
    sr = source_range.unsqueeze(-1).expand(-1, -1, 4).reshape(b, -1)
    sp = source_phi.unsqueeze(-1).expand(-1, -1, 4).reshape(b, -1)
    if source_confidence is not None:
        if source_confidence.shape != (b, p):
            raise ValueError('source_confidence must be [B,P]')
        src_conf = source_confidence.unsqueeze(-1).expand(-1, -1, 4).reshape(b, -1)
    maxw = torch.zeros((b, h * w), device=device, dtype=dtype).scatter_reduce(1, index, contrib, 'amax', include_self=True)
    maximum = maxw.gather(1, index)
    eq = (contrib == maximum if source_confidence is not None else contrib >= maximum - 1e-07) & (contrib > 1e-06)
    sid_pos = torch.where(eq, sid, torch.full_like(sid, 2 ** 62))
    win_sid = torch.full((b, h * w), 2 ** 62, device=device, dtype=torch.long).scatter_reduce(1, index, sid_pos, 'amin', include_self=True)
    chosen = (sid == win_sid.gather(1, index)) & eq

    def pick(x):
        selected = torch.where(chosen, x, torch.zeros_like(x))
        count = torch.zeros((b, h * w), device=device, dtype=dtype).scatter_add(1, index, chosen.to(dtype))
        total = torch.zeros((b, h * w), device=device, dtype=x.dtype).scatter_add(1, index, selected)
        return total / count.clamp_min(1)
    mask = maxw > 1e-06
    confidence = pick(src_conf) if source_confidence is not None else 1 - torch.exp(-maxw)
    return {'depth': torch.where(mask, pick(dep), torch.zeros_like(maxw)).view(b, 1, h, w), 'valid': mask.view(b, 1, h, w), 'confidence': torch.where(mask, confidence, torch.zeros_like(maxw)).view(b, 1, h, w), 'source_id': torch.where(mask, win_sid, torch.full_like(win_sid, -1)).view(b, 1, h, w), 'source_range': torch.where(mask, pick(sr), torch.zeros_like(maxw)).view(b, 1, h, w), 'source_phi': torch.where(mask, pick(sp), torch.zeros_like(maxw)).view(b, 1, h, w), 'affinity': maxw.view(b, 1, h, w)}

class MySlopeGeoHead(nn.Module):

    @staticmethod
    def _scale(base, rel, conf, config):
        (uv, dep, valid, wt) = (base['projected_uv'], base['projected_depth'], base['projected_valid'], base['weight'])
        b = rel.shape[0]
        sampled = _sample_map(rel, uv[..., 0].reshape(b, -1), uv[..., 1].reshape(b, -1)).squeeze(1).view_as(dep)
        c = _sample_map(conf, uv[..., 0].reshape(b, -1), uv[..., 1].reshape(b, -1)).squeeze(1).view_as(dep)
        ok = valid & (sampled > 1e-06) & torch.isfinite(sampled) & torch.isfinite(dep)
        count = ok.reshape(b, -1).sum(1)
        logs = (torch.log(dep.clamp_min(1e-06)) - torch.log(sampled.clamp_min(1e-06))).reshape(b, -1)
        weights = (wt * c).reshape(b, -1).clamp_min(1e-06) * ok.reshape(b, -1).to(rel.dtype)
        order = torch.argsort(torch.where(ok.reshape(b, -1), logs, torch.full_like(logs, float('inf'))), dim=1)
        sorted_logs = logs.gather(1, order)
        sorted_weights = weights.gather(1, order)
        cumulative = sorted_weights.cumsum(1)
        half = 0.5 * sorted_weights.sum(1)
        med_idx = (cumulative >= half[:, None]).to(torch.int64).argmax(1)
        scales = torch.exp(sorted_logs.gather(1, med_idx[:, None]).squeeze(1)).clamp(0.05, 20.0)
        scale_valid = count >= 3
        return (torch.where(scale_valid, scales, torch.ones_like(scales)), scale_valid)
