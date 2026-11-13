import math
from types import SimpleNamespace
import torch
from torch import nn
from torch.nn import functional as F
from ..phase10c_v6r5.network import AngularNAV, NAVBlock, ChannelLN
from ..phase10c_v6r3.angular_inputs import sample_phi

def pool_echo_logits(logits, source):
    """Budget-weighted logits within (batch,bearing,echo_bin), mapped to slots."""
    valid = source.source_valid & (source.budget > 0)
    bins = source.echo_bin.long()
    weights = (source.budget * valid).detach().to(logits)
    same = (bins[..., :, None] == bins[..., None, :]).to(logits)
    denominator = (same * weights[..., None, :]).sum(-1)
    numerator = (same * (weights * logits)[..., None, :]).sum(-1)
    pooled = numerator / denominator.clamp_min(1e-12)
    return torch.where(valid, pooled, logits * 0)

class DualAngularNAV(AngularNAV):

    def __init__(self, c):
        super().__init__(c)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(c.outlier_seed)
            self.outlier_blocks = nn.ModuleList([NAVBlock(c) for _ in range(c.outlier_blocks)])
            self.outlier_head = nn.Sequential(ChannelLN(c.hidden), nn.Conv2d(c.hidden, c.hidden, 1), nn.GELU(), nn.Conv2d(c.hidden, 1, 1))
            nn.init.zeros_(self.outlier_head[-1].weight)
            nn.init.constant_(self.outlier_head[-1].bias, math.log(c.outlier_prior / (1 - c.outlier_prior)))

    def shared_inputs(self, source, evidence, vfov, hfov, range_max):
        p0 = source.base_phi
        (b, a, n) = p0.shape

        def scalar(x):
            return torch.as_tensor(x, device=p0.device, dtype=p0.dtype).reshape(-1, 1, 1).expand(b, 1, 1)
        (vf, hf, rm) = map(scalar, (vfov, hfov, range_max))
        theta = source.theta_rad
        valid = source.source_valid
        slot = torch.linspace(-1, 1, n, device=p0.device, dtype=p0.dtype)[None, None].expand_as(p0)
        eb = source.echo_bin.to(p0)
        eg = source.echo_group_id.to(p0)
        src = torch.stack((source.range_m / rm, source.base_weight, source.budget, valid.to(p0), theta / hf, p0 / vf, theta.sin(), theta.cos(), p0.sin(), p0.cos(), eb / eb.amax(-1, keepdim=True).clamp_min(1), eg / eg.amax(-1, keepdim=True).clamp_min(1), slot), 1)
        m = valid.transpose(1, 2)[:, None]
        x = self.stem(torch.cat((src, sample_phi(evidence, p0, vf)), 1).transpose(2, 3)) * m
        pad = 3 * ((n + 2) // 3) - n
        geom = torch.stack((theta / hf, p0 / vf, vf.expand_as(p0), hf.expand_as(p0)), 1).transpose(2, 3)
        gm = F.pad(m.to(x), (0, 0, 0, pad))
        gp = F.pad(geom * m, (0, 0, 0, pad))
        count = F.avg_pool2d(gm, (3, 1), stride=(3, 1)) * 3
        mean = F.avg_pool2d(gp, (3, 1), stride=(3, 1)) * 3 / count.clamp_min(1)
        return (x, m, self.position(mean) * (count > 0), vf)

    def forward(self, source, evidence, vfov, hfov, range_max):
        (shared, m, pos, vf) = self.shared_inputs(source, evidence, vfov, hfov, range_max)
        x = shared
        for block in self.blocks:
            x = block(x, m, pos)
        y = shared
        for block in self.outlier_blocks:
            y = block(y, m, pos)
        valid = source.source_valid
        p0 = source.base_phi
        raw = self.head(x)[:, 0].transpose(1, 2) * valid
        requested = vf * raw.tanh() * valid
        proposed = p0 + requested
        phi = torch.where(valid, proposed.clamp(-vf / 2, vf / 2), p0)
        slot_logits = self.outlier_head(y)[:, 0].transpose(1, 2)
        logits = pool_echo_logits(slot_logits, source)
        probability = logits.sigmoid() * valid
        return SimpleNamespace(phi0=p0, raw=raw, feature=x, delta_requested=requested, delta_applied=phi - p0, phi_proposed=proposed, phi=phi, boundary_clipped=valid & (phi != proposed), source_metadata=source, outlier_slot_logits=slot_logits, outlier_logits=logits, outlier_prob=probability)
