import torch

def query(phi, segments, segment_valid):
    dtype = phi.dtype
    angles = phi.double()
    geometry = segments.double()
    p = geometry[..., 0, :]
    d = geometry[..., 1, :] - p
    u = torch.stack((angles.cos(), angles.sin()), -1)
    den = u[..., None, 0] * d[..., None, :, 1] - u[..., None, 1] * d[..., None, :, 0]
    cross = p[..., 0] * d[..., 1] - p[..., 1] * d[..., 0]
    safe = torch.where(den.abs() > 1e-12, den, torch.ones_like(den))
    r = cross[..., None, :] / safe
    t = (p[..., None, :, 0] * u[..., None, 1] - p[..., None, :, 1] * u[..., None, 0]) / safe
    hit = segment_valid[..., None, :] & (den.abs() > 1e-12) & (r > 0) & (t >= -1e-07) & (t <= 1 + 1e-07)
    candidates = r.masked_fill(~hit, float('inf'))
    winner = candidates.detach().argmin(-1, keepdim=True)
    valid = hit.any(-1)
    value = r.gather(-1, winner).squeeze(-1)
    value = torch.where(valid, value, torch.zeros_like(value))
    return (value.to(dtype), valid)

def support_distance(phi, segments, segment_valid):
    angles = torch.atan2(segments[..., 1], segments[..., 0])
    lo = angles.amin(-1)
    hi = angles.amax(-1)
    signed = (phi[..., None] - lo[..., None, :]).clamp_max(0) + (phi[..., None] - hi[..., None, :]).clamp_min(0)
    index = signed.detach().abs().masked_fill(~segment_valid[..., None, :], float('inf')).argmin(-1, keepdim=True)
    distance = signed.gather(-1, index).squeeze(-1)
    return torch.where(segment_valid.any(-1)[..., None], distance, torch.zeros_like(distance))
