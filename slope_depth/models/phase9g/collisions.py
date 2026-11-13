from __future__ import annotations
import torch
from .contracts import CollisionResult

def select_modes(render, batch_size, hw, config):
    """Nontransitive diameter clusters; retain subpixel anchors in the chosen mode."""
    (h, w) = hw
    pixels = batch_size * h * w
    (x, y) = render.uv.detach().round().long().unbind(-1)
    footprint = render.batch * h * w + y.clamp(0, h - 1) * w + x.clamp(0, w - 1)
    live = render.valid.clone()
    mode = torch.full_like(render.batch, -1)
    (qualities, z_values, unique_counts) = ([], [], [])
    (mode_depth, mode_mass, mode_variance) = ([], [], [])
    for k in range(config.max_modes):
        nearest = render.radial.new_full((pixels,), float('inf'))
        nearest.scatter_reduce_(0, footprint[live], render.radial.detach()[live], reduce='amin', include_self=True)
        diameter = torch.maximum(nearest.new_full((pixels,), config.mode_absolute_m), nearest * config.mode_relative)
        member = live & (render.radial.detach() - nearest[footprint] <= diameter[footprint])
        mode[member] = k
        mass = render.weight.new_zeros(pixels).scatter_add(0, footprint[member], render.weight.detach()[member])
        quality = render.weight.new_zeros(pixels).scatter_add(0, footprint[member], (render.weight * render.quality).detach()[member]) / mass.clamp_min(1e-20)
        depth = render.radial.new_zeros(pixels).scatter_add(0, footprint[member], (render.weight * render.radial).detach()[member]) / mass.clamp_min(1e-20)
        variance = render.radial.new_zeros(pixels).scatter_add(0, footprint[member], (render.weight * (render.radial - depth[footprint]).square()).detach()[member]) / mass.clamp_min(1e-20)
        mode_depth.append(depth)
        mode_mass.append(mass)
        mode_variance.append(variance)
        z = render.z.new_full((pixels,), float('inf'))
        z.scatter_reduce_(0, footprint[member], render.z.detach()[member], reduce='amin', include_self=True)
        ids = torch.stack((footprint[:, None].expand(-1, 2), render.bearing[:, None].expand(-1, 2), render.endpoint_echo), -1)
        pair_live = member[:, None] & (render.endpoint_budget.detach() > 0)
        unique = torch.unique(ids[pair_live], dim=0)
        counts = torch.zeros(pixels, device=render.batch.device, dtype=torch.long)
        if len(unique):
            counts.scatter_add_(0, unique[:, 0], torch.ones_like(unique[:, 0]))
        qualities.append(quality)
        z_values.append(z)
        unique_counts.append(counts)
        live &= ~member
    (quality, z, counts) = [torch.stack(value, -1) for value in (qualities, z_values, unique_counts)]
    overflow = torch.zeros(pixels, device=render.batch.device, dtype=torch.long).scatter_add(0, footprint[live], torch.ones_like(footprint[live])) > 0
    chosen = z.argmin(-1)
    nearest_quality = quality.gather(-1, chosen[:, None]).squeeze(-1)
    echoes = counts.gather(-1, chosen[:, None]).squeeze(-1)
    present = torch.isfinite(z).any(-1)
    rejected = present & ((nearest_quality < config.mode_quality) | (echoes == 0) | overflow)
    accepted = render.valid & (mode == chosen[footprint]) & ~rejected[footprint]
    occluded = render.valid & ~accepted & ~rejected[footprint]

    def ledger(mask):
        charge = render.endpoint_budget[mask].double().sum(-1)
        return charge.new_zeros(batch_size).scatter_add(0, render.batch[mask], charge)
    shape = (batch_size, 1, h, w)
    coverage_rejected = render.coverage_rejected if render.coverage_rejected is not None else torch.zeros_like(render.valid)
    return CollisionResult(render.batch[accepted], render.uv[accepted], render.radial[accepted], render.weight[accepted], accepted.nonzero().squeeze(-1), rejected.reshape(shape), ((torch.isfinite(z).sum(-1) > 1) | overflow).reshape(shape), torch.isfinite(z).sum(-1).reshape(shape), echoes.reshape(shape), ledger(accepted), ledger(~render.valid & ~coverage_rejected), ledger(occluded), ledger(render.valid & rejected[footprint] | coverage_rejected), torch.stack(mode_depth, -1).reshape(batch_size, h, w, config.max_modes), torch.stack(mode_mass, -1).reshape(batch_size, h, w, config.max_modes), torch.stack(mode_variance, -1).reshape(batch_size, h, w, config.max_modes), quality.reshape(batch_size, h, w, config.max_modes), counts.reshape(batch_size, h, w, config.max_modes), ledger(coverage_rejected))
