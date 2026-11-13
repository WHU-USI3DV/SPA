from types import SimpleNamespace
import torch
from ..phase9g.projection import backproject_radial

def radial_to_sonar(depth, K, T_cam_from_sonar):
    camera = backproject_radial(depth, K)
    inv = torch.linalg.inv(T_cam_from_sonar)
    xyz = torch.einsum('bij,bhwj->bhwi', inv[:, :3, :3], camera) + inv[:, None, None, :3, 3]
    r = xyz.norm(dim=-1)
    theta = torch.atan2(xyz[..., 0], xyz[..., 2])
    phi = torch.atan2(xyz[..., 1], xyz[..., [0, 2]].norm(dim=-1))
    return (xyz, r, theta, phi)

@torch.no_grad()
def angular_evidence(frontend, rgb, K, T, hfov, vfov, a, h_phi, theta_sign, range_max):
    d = frontend.d0.detach()
    b = d.shape[0]
    (xyz, r, theta, phi) = radial_to_sonar(d, K, T)
    hf = torch.as_tensor(hfov, device=d.device).reshape(-1, 1, 1)
    vf = torch.as_tensor(vfov, device=d.device).reshape(-1, 1, 1)
    ai = ((theta / theta_sign / hf + 0.5) * a - 0.5).round().long()
    pi = ((phi / vf + 0.5) * (h_phi - 1)).round().long()
    valid = torch.isfinite(d[:, 0]) & (d[:, 0] > 0) & frontend.scale_valid[:, None, None] & torch.isfinite(xyz).all(-1) & (xyz[..., 2] > 0) & (theta.abs() <= hf / 2) & (phi.abs() <= vf / 2) & (ai >= 0) & (ai < a) & (pi >= 0) & (pi < h_phi)
    index = torch.arange(b, device=d.device)[:, None, None] * a * h_phi + ai * h_phi + pi
    ii = index[valid]
    rr = r[valid]
    cells = b * a * h_phi
    near = r.new_full((cells,), float('inf')).scatter_reduce_(0, ii, rr, reduce='amin')
    far = r.new_zeros(cells).scatter_reduce_(0, ii, rr, reduce='amax')
    count = r.new_zeros(cells).scatter_add_(0, ii, torch.ones_like(rr))
    pixel_ids = torch.arange(r.numel(), device=d.device).reshape_as(r)
    winner = torch.full((cells,), r.numel(), device=d.device, dtype=torch.long)
    hit = rr == near[ii]
    winner.scatter_reduce_(0, ii[hit], pixel_ids[valid][hit], reduce='amin')
    attrs = torch.cat((r[:, None] / range_max, frontend.relative.detach().clamp_min(1e-06).log(), frontend.visual_reliability.detach(), frontend.boundary.detach(), rgb.detach()), 1)
    flat = attrs.permute(0, 2, 3, 1).reshape(-1, 7)
    selected = flat[winner.clamp_max(flat.shape[0] - 1)]
    live = count > 0
    selected = torch.where(live[:, None], selected, 0)
    extra = torch.stack((live.to(d), count.log1p(), (far - near > 0.1) & live), -1).to(d)
    evidence = torch.cat((selected, extra), -1).reshape(b, a, h_phi, 10).permute(0, 3, 1, 2)
    grid = torch.linspace(-0.5, 0.5, h_phi, device=d.device, dtype=d.dtype)[None] * vf.reshape(b, 1)
    return SimpleNamespace(value=evidence, valid=live.reshape(b, 1, a, h_phi), phi_grid=grid, channel_schema='r_s/rmax,log_relative,confidence,boundary,R,G,B,valid,log1p(count),conflict')

def sample_phi(evidence, phi, vfov):
    """Physical node interpolation, ascending or descending phi grids."""
    (value, valid, grid) = (evidence.value, evidence.valid, evidence.phi_grid)
    if bool((grid[:, 1:] < grid[:, :-1]).all()):
        value = value.flip(-1)
        valid = valid.flip(-1)
        grid = grid.flip(-1)
    if not bool((grid[:, 1:] > grid[:, :-1]).all()):
        raise ValueError('nonmonotone phi grid')
    (b, c, a, h) = value.shape
    x = ((phi - grid[:, None, :1]) / (grid[:, None, -1:] - grid[:, None, :1]) * (h - 1)).clamp(0, h - 1)
    lo = x.detach().floor().long()
    hi = (lo + 1).clamp_max(h - 1)
    f = x - lo
    vl = valid[:, 0].gather(-1, lo).to(value)
    vh = valid[:, 0].gather(-1, hi).to(value)
    wl = (1 - f) * vl
    wh = f * vh
    out = (value.gather(-1, lo[:, None].expand(-1, c, -1, -1)) * wl[:, None] + value.gather(-1, hi[:, None].expand(-1, c, -1, -1)) * wh[:, None]) / (wl + wh)[:, None].clamp_min(1e-08)
    inside = (phi >= grid[:, None, :1]) & (phi <= grid[:, None, -1:])
    return out * inside[:, None]
