import math
import torch
from torch import nn
from torch.nn import functional as F
from ..phase10c_v6r5.network import AngularNAV, NAVBlock, ChannelLN
from ..phase10c_v6r3.angular_inputs import sample_phi
from ..phase10c_v6r6.network import pool_echo_logits

class AngleConditionedNAV(AngularNAV):
    input_schema = AngularNAV.input_schema + ',outlier_only:raw_angle_pre_tanh'

    def __init__(self, c):
        super().__init__(c)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(c.outlier_seed)
            self.outlier_stem = nn.Sequential(nn.Conv2d(24, c.hidden, 1), ChannelLN(c.hidden), nn.GELU(), nn.Conv2d(c.hidden, c.hidden, 1))
            self.outlier_position = nn.Sequential(nn.Conv2d(4, c.token_dim, 1), nn.GELU(), nn.Conv2d(c.token_dim, c.token_dim, 1))
            self.outlier_blocks = nn.ModuleList([NAVBlock(c) for _ in range(c.outlier_blocks)])
            self.outlier_head = nn.Sequential(ChannelLN(c.hidden), nn.Conv2d(c.hidden, c.hidden, 1), nn.GELU(), nn.Conv2d(c.hidden, 1, 1))
            nn.init.zeros_(self.outlier_head[-1].weight)
            nn.init.constant_(self.outlier_head[-1].bias, math.log(c.outlier_prior / (1 - c.outlier_prior)))

    def outlier_inputs(self, source, evidence, vfov, hfov, range_max, raw):
        p0 = source.base_phi
        (b, a, n) = p0.shape

        def scalar(x):
            return torch.as_tensor(x, device=p0.device, dtype=p0.dtype).reshape(-1, 1, 1).expand(b, 1, 1)
        (vf, hf, rm) = map(scalar, (vfov, hfov, range_max))
        (theta, valid) = (source.theta_rad, source.source_valid)
        slot = torch.linspace(-1, 1, n, device=p0.device, dtype=p0.dtype)[None, None].expand_as(p0)
        (eb, eg) = (source.echo_bin.to(p0), source.echo_group_id.to(p0))
        src = torch.stack((source.range_m / rm, source.base_weight, source.budget, valid.to(p0), theta / hf, p0 / vf, theta.sin(), theta.cos(), p0.sin(), p0.cos(), eb / eb.amax(-1, keepdim=True).clamp_min(1), eg / eg.amax(-1, keepdim=True).clamp_min(1), slot), 1)
        inputs23 = torch.cat((src, sample_phi(evidence, p0, vf)), 1).transpose(2, 3)
        m = valid.transpose(1, 2)[:, None]
        inputs24 = torch.cat((inputs23, raw.transpose(1, 2)[:, None]), 1)
        x = self.outlier_stem(inputs24) * m
        pad = 3 * ((n + 2) // 3) - n
        geom = torch.stack((theta / hf, p0 / vf, vf.expand_as(p0), hf.expand_as(p0)), 1).transpose(2, 3)
        gm = F.pad(m.to(x), (0, 0, 0, pad))
        gp = F.pad(geom * m, (0, 0, 0, pad))
        count = F.avg_pool2d(gm, (3, 1), stride=(3, 1)) * 3
        mean = F.avg_pool2d(gp, (3, 1), stride=(3, 1)) * 3 / count.clamp_min(1)
        return (x, m, self.outlier_position(mean) * (count > 0))

    def forward(self, source, evidence, vfov, hfov, range_max):
        p = super().forward(source, evidence, vfov, hfov, range_max)
        (x, mask, pos) = self.outlier_inputs(source, evidence, vfov, hfov, range_max, p.raw)
        for block in self.outlier_blocks:
            x = block(x, mask, pos)
        slot_logits = self.outlier_head(x)[:, 0].transpose(1, 2)
        p.outlier_slot_logits = slot_logits
        p.outlier_logits = pool_echo_logits(slot_logits, source)
        p.outlier_prob = p.outlier_logits.sigmoid() * source.source_valid
        return p
