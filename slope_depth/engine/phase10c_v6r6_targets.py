"""Training-only GT envelopes in sonar coordinates. No prediction dependency."""
import torch
from ..models.phase10c_v6r3.angular_inputs import radial_to_sonar
SCHEMA = 'phase10c.v6r6.range_envelope.v1'
NUMERIC_TOLERANCE_M = 1e-07

@torch.no_grad()
def build_envelopes(target, valid, K, T, hfov, vfov, bearings, theta_sign=1.0):
    depth = target.detach().double()
    (xyz, r, theta, phi) = radial_to_sonar(depth, K.double(), T.double())
    b = r.shape[0]
    hf = hfov.double().reshape(b, 1, 1)
    vf = vfov.double().reshape(b, 1, 1)
    normalized = theta / theta_sign / hf + 0.5
    good = valid[:, 0].bool() & torch.isfinite(depth[:, 0]) & (depth[:, 0] > 0) & torch.isfinite(xyz).all(-1) & (xyz[..., 2] > 0) & (theta.abs() <= hf / 2) & (phi.abs() <= vf / 2) & (normalized >= 0) & (normalized <= 1)
    ai = (normalized * bearings).floor().long().clamp(0, bearings - 1)
    ids = (torch.arange(b, device=r.device)[:, None, None] * bearings + ai)[good]
    rv = r[good]
    size = b * bearings
    lo = r.new_full((size,), float('inf')).scatter_reduce_(0, ids, rv, reduce='amin')
    hi = r.new_full((size,), -float('inf')).scatter_reduce_(0, ids, rv, reduce='amax')
    count = torch.zeros(size, device=r.device, dtype=torch.long).scatter_add_(0, ids, torch.ones_like(ids))
    live = count > 0
    return dict(r_min=torch.where(live, lo, 0).reshape(b, bearings), r_max=torch.where(live, hi, 0).reshape(b, bearings), count=count.reshape(b, bearings))

@torch.no_grad()
def source_labels(envelope, source, margin_m=0.1):
    lo = (envelope['r_min'] - margin_m).clamp_min(0)[..., None]
    hi = (envelope['r_max'] + margin_m)[..., None]
    rr = source.range_m.double()
    known = (envelope['count'] > 0)[..., None] & source.source_valid & (source.budget > 0)
    label = ((rr < lo - NUMERIC_TOLERANCE_M) | (rr > hi + NUMERIC_TOLERANCE_M)) & known
    return (label.to(source.range_m), known)
