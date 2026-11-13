import torch
from .contracts import RenderBatch

def pack_sources(source, order, projection, config, *, coverage_logits=None):
    (bi, ai, si) = source.source_valid.nonzero(as_tuple=True)
    rr = source.range_m[bi, ai, si]
    budget = source.budget[bi, ai, si]
    endpoint = torch.stack((si, si), -1)
    echo = source.echo_group_id[bi, ai, si]
    result = RenderBatch(batch=bi, bearing=ai, segment=torch.full_like(si, -1), endpoint_source=endpoint, endpoint_echo=torch.stack((echo, echo), -1), t=torch.zeros_like(rr), range_m=rr, phi=order.phi[bi, ai, si], uv=projection.uv[bi, ai, si], radial=projection.radial[bi, ai, si], z=projection.z[bi, ai, si], quality=source.base_weight[bi, ai, si], endpoint_budget=torch.stack((budget, torch.zeros_like(budget)), -1), valid=projection.in_roi[bi, ai, si], unresolved=0, over_budget=0)
    if coverage_logits is not None:
        from .coverage import mask_render
        result = mask_render(result, coverage_logits, config.coverage_threshold, False)
    return result
