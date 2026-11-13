import math
import torch
from .phase10c_v6r5_geometry import query, support_distance

def keep_release(phi, phi0, r, q0, pool, budget, W, c):
    e0 = (r - q0).abs().detach()
    gate = (torch.log(e0.clamp_min(c.tau_keep_m) / c.tau_keep_m) / math.log(c.tau_free_m / c.tau_keep_m)).clamp(0, 1).detach()
    lo = (1 - gate) * phi0 - gate * W / 2
    hi = (1 - gate) * phi0 + gate * W / 2
    excess = (lo - phi).relu() + (phi - hi).relu()
    weights = (pool * budget).detach()
    return ((weights * (excess / W).square()).sum() / weights.sum().clamp_min(1e-12), gate)

def normalize(values, live, floor):
    any_live = live.any(-1, keepdim=True)
    low = values.masked_fill(~live, float('inf')).amin(-1, keepdim=True)
    high = values.masked_fill(~live, -float('inf')).amax(-1, keepdim=True)
    low = torch.where(any_live, low, torch.zeros_like(low))
    high = torch.where(any_live, high, torch.zeros_like(high))
    return ((values - low) / (high - low).clamp_min(floor), high - low)

def shape_rule(phi, r, q, q_valid, pool, budget, W, segments, segment_valid, c):
    weights = (budget * pool).detach()
    B = weights.sum(-1)
    paired = pool & q_valid
    (rn, _) = normalize(r, paired, c.amplitude_floor_m)
    (qn, span) = normalize(q, paired, c.amplitude_floor_m)
    residual = (rn - qn).square()
    core = (weights * torch.where(paired, residual, torch.zeros_like(residual))).sum(-1) / B.clamp_min(1e-12)
    complete = (~pool | q_valid).all(-1)
    guarded = torch.where(complete, core, torch.ones_like(core))
    distance = support_distance(phi, segments, segment_valid) / W
    restore = (weights * distance.square()).sum(-1) / B.clamp_min(1e-12)
    per = guarded + c.support_restore * restore
    loss = (B * per).sum() / B.sum().clamp_min(1e-12)
    return (loss, dict(fixed_shape_budget=float(B.sum().detach()), query_supported_budget=float((weights * q_valid).sum().detach()), incomplete_bearings=int(((B > 0) & ~complete).sum()), shape_core_active_bearings=int(((B > 0) & complete).sum()), shape_core_active_budget=float(B[complete].sum().detach()), shape_guard_budget=float(B[~complete].sum().detach()), q_span_mean_m=float(span.squeeze(-1)[B > 0].detach().mean()) if bool((B > 0).any()) else 0.0, empty_shape_supervision=not bool((B > 0).any())))

def density_rule(phi, valid, budget, W, kappa, source_id=None):
    live = valid & (budget > 0)
    b = budget * live
    if source_id is not None:
        ids = source_id.argsort(dim=-1, stable=True)
        phi = phi.gather(-1, ids)
        live = live.gather(-1, ids)
        b = b.gather(-1, ids)
    order = phi.detach().masked_fill(~live, float('inf')).argsort(dim=-1, stable=True)
    angles = phi.gather(-1, order)
    beta = b.gather(-1, order)
    n = live.sum(-1, keepdim=True)
    h = kappa * W / (n - 1).clamp_min(1)
    gap = angles[..., None, :] - angles[..., :, None]
    triangle = torch.ones((phi.shape[-1], phi.shape[-1]), device=phi.device, dtype=torch.bool).triu(1)
    pairs = beta[..., :, None] * beta[..., None, :] * triangle
    Z = pairs.sum((-2, -1))
    penalty = (1 - gap / h[..., None]).relu().square()
    per = (pairs * penalty).sum((-2, -1)) / Z.clamp_min(1e-12)
    B = b.sum(-1) * (Z > 0)
    return (B * per).sum() / B.sum().clamp_min(1e-12)

def loss_components(result):
    aux = result.aux['phase10c_v6r5_aux']
    s = aux.sources
    p = aux.prediction
    c = aux.model.config
    phi = p.phi
    W = aux.inputs['vfov_rad'].reshape(-1, 1, 1)
    zero = phi.sum() * 0
    mask = result.valid_mask.bool() & torch.isfinite(result.target) & (result.target >= 0.5) & (result.target <= 4.5)
    if not bool(mask.any()):
        raise RuntimeError('r5 no valid depth pixels')
    terms = dict(depth=(result.prediction[mask] - result.target[mask]).square().mean(), L1=zero, L2=zero, L3=zero)
    aux.rule_stats = dict(rules_enabled=c.rules_enabled)
    if c.rules_enabled:
        if not hasattr(aux.model, 'rule_cache'):
            raise RuntimeError('r5 DG requires verified rule geometry cache')
        st = aux.model.rule_cache.get_batch(aux, result.target, result.valid_mask, c)
        (q, valid) = query(phi, st['segments'], st['segment_valid'])
        (terms['L1'], gate) = keep_release(phi, p.phi0, s.range_m, st['q0'], st['pool1'], s.budget, W, c)
        (terms['L2'], stats) = shape_rule(phi, s.range_m, q, valid, st['pool2'], s.budget, W, st['segments'], st['segment_valid'], c)
        terms['L3'] = density_rule(phi, s.source_valid, s.budget, W, c.density_kappa, s.source_id)
        (_, angle_span) = normalize(phi, s.source_valid, 1e-12)
        (_, source_span) = normalize(s.range_m, st['pool2'], c.amplitude_floor_m)
        aux.rule_stats.update(stats, angle_span_mean_rad=float(angle_span.detach().mean()), source_span_mean_m=float(source_span.detach().mean()), initial_support_budget=float((st['pool1'] * s.budget).sum()), total_source_budget=float((s.source_valid * s.budget).sum()), gate_mean=float(gate[st['pool1']].mean()) if bool(st['pool1'].any()) else 0.0)
    aux.loss_tensors = terms
    return terms

def compose(terms, c):
    return terms['depth'] + c.lambda1 * terms['L1'] + c.lambda2 * terms['L2'] + c.lambda3 * terms['L3'] + terms.get('compatible_weighted', 0)
