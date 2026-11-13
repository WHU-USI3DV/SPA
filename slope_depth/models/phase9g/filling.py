from __future__ import annotations
import math
import torch
from torch.nn import functional as F
from .contracts import FillResult

def shift(value, dy, dx):
    """Output at p reads input p+(dy,dx); outside values are zero."""
    (h, w) = value.shape[-2:]
    padded = F.pad(value, (max(-dx, 0), max(dx, 0), max(-dy, 0), max(dy, 0)))
    return padded[..., max(dy, 0):max(dy, 0) + h, max(dx, 0):max(dx, 0) + w]

def guide_edges(rgb, frontend, config):
    logd = frontend.d0.detach().clamp_min(1e-06).log()
    cv = frontend.visual_reliability.detach()
    edges = []
    for (dy, dx) in ((0, 1), (1, 0)):
        color = (rgb.detach() - shift(rgb.detach(), dy, dx)).abs().sum(1, keepdim=True)
        jump = (logd - shift(logd, dy, dx)).abs()
        trust = torch.minimum(cv, shift(cv, dy, dx))
        compatible = ~((trust >= config.reliable_edge) & (jump > config.depth_edge_log))
        inside = shift(torch.ones_like(logd), dy, dx).bool()
        edges.append((compatible & inside).to(logd) * torch.exp(-color / config.color_sigma - trust * jump / config.depth_sigma))
    return edges

def bilinear_operator(batch, uv, hw):
    (h, w) = hw
    xy = uv.detach().floor().long()
    (x, y) = xy.unbind(-1)
    frac = uv - xy.to(uv)
    (fx, fy) = frac.unbind(-1)
    index = torch.stack((y * w + x, y * w + (x + 1).clamp_max(w - 1), (y + 1).clamp_max(h - 1) * w + x, (y + 1).clamp_max(h - 1) * w + (x + 1).clamp_max(w - 1)), -1)
    weight = torch.stack(((1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy), -1)
    return (index + batch[:, None] * h * w, weight)

def apply_a(value, index, weight):
    return (value.reshape(-1)[index] * weight).sum(-1)

def apply_at(value, index, weight, shape):
    out = value.new_zeros(math.prod(shape))
    out.scatter_add_(0, index.reshape(-1), (value[:, None] * weight).reshape(-1))
    return out.reshape(shape)

def anchor_system(collision, frontend, config):
    shape = frontend.d0.shape
    (index, aw) = bilinear_operator(collision.batch, collision.uv, shape[-2:])
    sampled_d0 = apply_a(frontend.d0, index, aw).clamp_min(1e-06)
    residual = (collision.radial.clamp_min(1e-06).log() - sampled_d0.log()).clamp(-config.residual_cap, config.residual_cap)
    valid_scale = frontend.scale_valid[collision.batch]
    weight = collision.weight * valid_scale.to(collision.weight)
    mass = apply_at(weight, index, aw, shape)
    numerator = apply_at(weight * residual, index, aw, shape)
    return (index, aw, residual, weight, mass, numerator)

def supercover_path(dy, dx):
    events = [(float(i + 0.5) / abs(dx), 0, 1 if dx > 0 else -1) for i in range(abs(dx))]
    events += [(float(i + 0.5) / abs(dy), 1, 1 if dy > 0 else -1) for i in range(abs(dy))]
    y = x = 0
    path = []
    for (_, axis, sign) in sorted(events):
        if axis == 0:
            path.append((0, y, min(x, x + sign)))
            x += sign
        else:
            path.append((1, min(y, y + sign), x))
            y += sign
    return path

def local_fill(mass, numerator, edges, config, consumer='bilateral'):
    total = torch.zeros_like(mass)
    value = torch.zeros_like(mass)
    distance = torch.full_like(mass, float('inf'))
    nearest = torch.zeros_like(mass)
    for dy in range(-config.radius, config.radius + 1):
        for dx in range(-config.radius, config.radius + 1):
            d2 = dx * dx + dy * dy
            if d2 > config.radius ** 2:
                continue
            kernel = torch.ones_like(mass)
            for (axis, yy, xx) in supercover_path(dy, dx):
                kernel = kernel * shift(edges[axis], yy, xx)
            kernel = kernel * math.exp(-d2 / (2 * config.spatial_sigma ** 2))
            neighbor_mass = shift(mass, dy, dx)
            allowed = (kernel.detach() > 0) & (neighbor_mass.detach() > 0)
            closer = allowed & (math.sqrt(d2) < distance)
            distance = torch.where(closer, math.sqrt(d2), distance)
            nearest = torch.where(closer, shift(numerator, dy, dx) / neighbor_mass.clamp_min(1e-20), nearest)
            total = total + kernel * neighbor_mass
            value = value + kernel * shift(numerator, dy, dx)
    active = torch.isfinite(distance)
    if consumer == 'nearest':
        e = torch.where(active, nearest, 0)
    else:
        strength = (total / config.mass_scale).clamp(max=1) * torch.exp(-distance.square() / (2 * config.radius ** 2))
        e = torch.where(active, strength * value / total.clamp_min(1e-20), 0)
    return (e, distance.detach(), active.detach())

def fill(collision, frontend, rgb, config, consumer=None):
    consumer = consumer or config.consumer
    (index, aw, r, weight, mass, numerator) = anchor_system(collision, frontend, config)
    edges = guide_edges(rgb, frontend, config)
    anchor_depth = apply_at(weight * collision.radial, index, aw, mass.shape) / mass.clamp_min(1e-20)
    for (i, (dy, dx)) in enumerate(((0, 1), (1, 0))):
        adjacent = (mass.detach() > 0) & (shift(mass.detach(), dy, dx) > 0)
        jump = (anchor_depth.detach().clamp_min(1e-06).log() - shift(anchor_depth.detach(), dy, dx).clamp_min(1e-06).log()).abs()
        edges[i] = edges[i] * ~(adjacent & (jump > config.depth_edge_log))
    (local, distance, active) = local_fill(mass, numerator, edges, config, consumer if consumer == 'nearest' else 'bilateral')
    solver = {}
    if consumer == 'd0':
        e = torch.zeros_like(frontend.d0)
    elif consumer == 'wls':
        from .wls import solve_wls
        mu = config.mu_min + 0.1 * frontend.visual_reliability.detach() + 0.1 * (distance.nan_to_num(posinf=config.radius) / config.radius).square()
        (e, solver) = solve_wls(index, aw, weight, r, edges, mu, active, config)
    elif consumer == 'legacy':
        from ..geometry import winner_splat, BoundaryAwareSparseExpander, MySlopeGeoHeadConfig
        outputs = []
        for bi in range(rgb.shape[0]):
            mask = collision.batch == bi
            uv = collision.uv[mask][None]
            d = collision.radial[mask][None]
            wt = weight[mask][None]
            ids = torch.arange(d.numel(), device=d.device)[None]
            sparse = winner_splat(uv, d, wt, wt > 0, ids, d, d * 0, tuple(rgb.shape[-2:]))
            expanded = BoundaryAwareSparseExpander(MySlopeGeoHeadConfig())(sparse['depth'], sparse['valid'], sparse['confidence'], sparse['source_id'], sparse['source_range'], sparse['source_phi'], rgb[bi:bi + 1].mean(1, keepdim=True), frontend.d0[bi:bi + 1], frontend.visual_reliability[bi:bi + 1], frontend.boundary[bi:bi + 1])
            outputs.append(torch.where(expanded['valid'], expanded['depth'].clamp_min(1e-06).log() - frontend.d0[bi:bi + 1].log(), 0))
        e = torch.cat(outputs)
    else:
        e = local
    e = e.clamp(-config.residual_cap, config.residual_cap) * frontend.scale_valid[:, None, None, None]
    supported = mass.detach() > 0
    filled = active & ~supported & frontend.scale_valid[:, None, None, None]
    return FillResult(frontend.d0 * e.exp(), e, supported, filled, ~(supported | filled), distance, solver)
