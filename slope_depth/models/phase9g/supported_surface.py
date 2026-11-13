from __future__ import annotations
import torch
from torch.nn import functional as F
from .contracts import SourceBatch

def batch_scalar(value, reference):
    b = reference.shape[0]
    out = torch.as_tensor(value, device=reference.device, dtype=reference.dtype).reshape(-1)
    if out.numel() not in {1, b} or not torch.isfinite(out).all() or (out <= 0).any():
        raise ValueError('geometry scalar must be positive finite scalar/[B]')
    return out.expand(b)

def sample_sources(sonar, range_max_m, hfov_rad, vfov_rad, n, theta_sign=1.0):
    """Stable discrete inverse CDF. No range interpolation across unsupported bins."""
    if sonar.ndim != 4 or sonar.shape[1] != 1 or (not sonar.is_floating_point()):
        raise ValueError('sonar must be floating [B,1,R,A]')
    if n < 0 or not torch.isfinite(sonar).all() or (sonar < 0).any() or (sonar > 1).any():
        raise ValueError('invalid source count/normalized sonar')
    (b, _, r, a) = sonar.shape
    (rmax, hfov, vfov) = [batch_scalar(v, sonar) for v in (range_max_m, hfov_rad, vfov_rad)]
    intensity = sonar[:, 0].transpose(1, 2).float()
    support = intensity > 1e-06
    ids = torch.arange(r, device=sonar.device).view(1, 1, r)
    ranges = ((ids + 0.5) / r * rmax[:, None, None]).expand_as(intensity)
    strength = intensity.pow(0.75)
    local = F.avg_pool1d(intensity.reshape(b * a, 1, r), 5, 1, 2).reshape_as(intensity)
    sharp = ((intensity - local) / (local + 0.05)).clamp(0, 1)
    quality = 0.35 + 0.65 * strength * (0.35 + 0.65 * sharp)
    cosine = strength.clamp(0.0001, 1 - 0.0001)
    slope = (cosine.reciprocal().square() - 1).clamp_min(0).sqrt().clamp(0.03, 20)
    mass = torch.where(support, quality / (ranges.clamp_min(0.0001) * slope), 0)
    cumulative = mass.double().cumsum(-1)
    cdf = cumulative / cumulative[..., -1:].clamp_min(1e-30)
    queries = torch.linspace(0, 1, n, dtype=torch.float64, device=sonar.device) if n != 1 else torch.tensor([0.5], dtype=torch.float64, device=sonar.device)
    q = queries.view(1, 1, n).expand(b, a, n).clone()
    first = support.long().argmax(-1, keepdim=True)
    last = r - 1 - support.flip(-1).long().argmax(-1, keepdim=True)
    index = torch.searchsorted(cdf.contiguous(), q.contiguous(), right=False).clamp_max(r - 1)
    index = index.maximum(first).minimum(last)
    if n:
        index[..., 0] = torch.where(q[..., 0] == 0, first.squeeze(-1), index[..., 0])
        index[..., -1] = torch.where(q[..., -1] == 1, last.squeeze(-1), index[..., -1])
    count = support.sum(-1, keepdim=True)
    slots = torch.arange(n, device=sonar.device).expand(b, a, n)
    single_slot = slots == n // 2
    valid = (count > 0).expand(b, a, n) & ((count != 1) | single_slot)
    q = torch.where((count == 1) & single_slot, 0.5, q).to(sonar.dtype)
    selected_range = torch.where(valid, ranges.gather(-1, index), 0)
    weight = torch.where(valid, strength.gather(-1, index), 0)
    phi = torch.where(valid, (0.5 - q) * vfov[:, None, None], 0)
    theta = theta_sign * ((torch.arange(a, device=sonar.device, dtype=sonar.dtype) + 0.5) / a - 0.5)[None, :, None] * hfov[:, None, None]
    represented = torch.zeros_like(intensity).scatter_add(-1, index, valid.to(intensity))
    budget = weight / represented.gather(-1, index).clamp_min(1)
    group = (support & ~F.pad(support[..., :-1], (1, 0), value=False)).long().cumsum(-1)
    return SourceBatch(selected_range, theta.expand(b, a, n), q, phi, weight, budget, slots.clone(), index, group.gather(-1, index), slots.clone(), valid, valid & (q == 0.5), (strength * support * (represented == 0)).sum(-1))
