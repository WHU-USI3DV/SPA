from dataclasses import dataclass
import torch
from ..models.phase10c_v6r3.angular_inputs import radial_to_sonar

@torch.no_grad()
def pixel_phi_radius(depth, K, T, center_phi):
    """Physical footprint of each original pixel, independent of teacher M.

    Corners use the same measured camera radial distance, then the exact
    camera-to-sonar transform. This is a bounded pixel support hypothesis,
    not interpolation into a missing pixel or a new acoustic measurement.
    """
    (b, _, h, w) = depth.shape
    (y, x) = torch.meshgrid(torch.arange(h, device=depth.device, dtype=depth.dtype), torch.arange(w, device=depth.device, dtype=depth.dtype), indexing='ij')
    offsets = depth.new_tensor([[-0.5, -0.5], [0.5, -0.5], [-0.5, 0.5], [0.5, 0.5]])
    xy = torch.stack((x, y), -1)[..., None, :] + offsets
    pixels = torch.cat((xy, torch.ones_like(xy[..., :1])), -1).expand(b, h, w, 4, 3)
    ray = torch.einsum('bij,bhwkj->bhwki', torch.linalg.inv(K), pixels)
    ray = ray / ray.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    camera = depth[:, 0, :, :, None, None] * ray
    inv = torch.linalg.inv(T)
    xyz = torch.einsum('bij,bhwkj->bhwki', inv[:, :3, :3], camera) + inv[:, None, None, None, :3, 3]
    corner_phi = torch.atan2(xyz[..., 1], xyz[..., [0, 2]].norm(dim=-1))
    return (corner_phi - center_phi[..., None]).abs().amax(-1)

@dataclass
class BearingReference:
    segments: torch.Tensor
    atoms: torch.Tensor
    grid: torch.Tensor
    atom_radius: float

@torch.no_grad()
def build_reference(aux, target, valid_mask, c):
    """No student output or GT mask in the D0 branch, even for empty GT."""
    inp = aux.inputs
    s = aux.sources
    front = aux.frontend
    if c.geometry_reference == 'GT':
        depth = target.detach()
        valid = valid_mask.bool() & torch.isfinite(depth) & (depth > 0)
    else:
        depth = front.d0.detach()
        valid = torch.isfinite(depth) & (depth > 0) & front.scale_valid[:, None, None, None]
        valid = valid & (front.visual_reliability.detach() > 0)
    (xyz, r, theta, phi) = radial_to_sonar(depth, inp['K_crop'], inp['T_cam_from_sonar'])
    atom_radius = pixel_phi_radius(depth, inp['K_crop'], inp['T_cam_from_sonar'], phi)
    valid = valid[:, 0] & torch.isfinite(xyz).all(-1) & (xyz[..., 2] > 0)
    (b, h, w) = r.shape
    references = []
    for bi in range(b):
        v = [xyz[bi, :-1, :-1], xyz[bi, :-1, 1:], xyz[bi, 1:, :-1], xyz[bi, 1:, 1:]]
        z = [depth[bi, 0, :-1, :-1], depth[bi, 0, :-1, 1:], depth[bi, 0, 1:, :-1], depth[bi, 0, 1:, 1:]]
        q = [valid[bi, :-1, :-1], valid[bi, :-1, 1:], valid[bi, 1:, :-1], valid[bi, 1:, 1:]]
        tris = []
        for ids in ((0, 1, 2), (1, 3, 2)):
            zz = torch.stack([z[i] for i in ids], -1)
            qq = torch.stack([q[i] for i in ids], -1).all(-1)
            good = qq & (zz.amax(-1) - zz.amin(-1) <= c.boundary_m)
            tris.append(torch.stack([v[i] for i in ids], -2)[good])
        tri = torch.cat(tris, 0)
        row = []
        vf = float(inp['vfov_rad'][bi])
        hf = float(inp['hfov_rad'][bi])
        a = s.range_m.shape[1]
        grid = torch.linspace(-vf / 2, vf / 2, c.reference_grid, device=r.device, dtype=r.dtype)
        for ai in range(a):
            bearing = s.theta_rad[bi, ai, 0]
            normal = torch.stack((bearing.cos(), bearing * 0, -bearing.sin()))
            signed = (tri * normal).sum(-1)
            crossing = (signed.amin(-1) <= 0) & (signed.amax(-1) >= 0)
            tr = tri[crossing]
            di = signed[crossing]
            intersections = []
            masks = []
            for (e, f) in ((0, 1), (1, 2), (2, 0)):
                den = di[:, e] - di[:, f]
                t = di[:, e] / torch.where(den.abs() > 1e-12, den, torch.ones_like(den))
                intersections.append(tr[:, e] + t[:, None] * (tr[:, f] - tr[:, e]))
                masks.append((den.abs() > 1e-12) & (t >= 0) & (t <= 1))
            points = torch.stack(intersections, 1)
            mask = torch.stack(masks, 1)
            pairs = ((0, 1), (0, 2), (1, 2))
            scores = torch.stack([(points[:, i] - points[:, j]).square().sum(-1).masked_fill(~(mask[:, i] & mask[:, j]), -1) for (i, j) in pairs], -1)
            win = scores.argmax(-1)
            keep = scores.amax(-1) > 1e-16
            allpairs = torch.stack([points[:, [i, j]] for (i, j) in pairs], 1)
            ends = allpairs[torch.arange(len(tr), device=r.device), win][keep]
            horizontal = ends[..., 0] * bearing.sin() + ends[..., 2] * bearing.cos()
            seg = torch.stack((horizontal, ends[..., 1]), -1)
            seg = seg[(horizontal > 0).all(-1)]
            angles = torch.atan2(seg[..., 1], seg[..., 0])
            overlap = (angles.amin(-1) <= vf / 2) & (angles.amax(-1) >= -vf / 2)
            seg = seg[overlap]
            angles = angles[overlap].clamp(-vf / 2, vf / 2)
            unit = torch.stack((angles.cos(), angles.sin()), -1)
            p = seg[:, 0]
            d = seg[:, 1] - p
            cross = p[:, 0] * d[:, 1] - p[:, 1] * d[:, 0]
            den = unit[..., 0] * d[:, None, 1] - unit[..., 1] * d[:, None, 0]
            rr = cross[:, None] / torch.where(den.abs() > 1e-12, den, torch.ones_like(den))
            seg = unit * rr[..., None]
            seg = seg[(rr > 0).all(-1) & ((seg[:, 1] - seg[:, 0]).square().sum(-1) > 1e-16)]
            atom_valid = valid[bi] & ((theta[bi] - bearing).abs() <= hf / a / 2) & (phi[bi].abs() <= vf / 2)
            atoms = torch.stack((phi[bi][atom_valid], r[bi][atom_valid]), -1)
            row.append(BearingReference(seg, atoms, grid, atom_radius[bi][atom_valid]))
        references.append(row)
    return references
