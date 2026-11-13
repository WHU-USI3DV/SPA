from types import SimpleNamespace
import torch
from torch import nn
from torch.nn import functional as F
from ..phase10c_v6r3.angular_inputs import sample_phi

class ChannelLN(nn.Module):

    def __init__(self, c):
        super().__init__()
        self.norm = nn.LayerNorm(c)

    def forward(self, x):
        return self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)

class VerticalAttention(nn.Module):

    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

    def forward(self, z, valid):
        (q, p, d) = z.shape
        qkv = self.qkv(self.ln1(z)).reshape(q, p, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        (query, key, value) = qkv.unbind(0)
        first = torch.arange(p, device=z.device)[None] == 0
        keys = valid | ~valid.any(-1, keepdim=True) & first
        y = F.scaled_dot_product_attention(query, key, value, attn_mask=keys[:, None, None, :], dropout_p=0.0)
        y = y.transpose(1, 2).reshape(q, p, d)
        z = (z + self.out(y)) * valid[..., None]
        return (z + self.ffn(self.ln2(z))) * valid[..., None]

class NAVBlock(nn.Module):

    def __init__(self, c):
        super().__init__()
        (C, D) = (c.hidden, c.token_dim)
        self.D = D
        self.ln = ChannelLN(C)
        self.mlp = nn.Sequential(nn.Conv2d(C, 2 * C, 1), nn.GELU(), nn.Conv2d(2 * C, C, 1))
        self.ln_conv = ChannelLN(C)
        self.conv1 = nn.Conv2d(C, C, 3, padding=1)
        self.ln_mid = ChannelLN(C)
        self.conv2 = nn.Conv2d(C, C, 3, padding=1)
        self.patch = nn.Conv2d(C, D, (3, 5), stride=(3, 1), padding=(0, 2))
        self.mask_embed = nn.Conv2d(1, D, (3, 5), stride=(3, 1), padding=(0, 2), bias=False)
        self.vertical = nn.ModuleList([VerticalAttention(D, c.heads) for _ in range(c.vertical_layers)])
        self.decode = nn.Conv2d(D, 3 * C, 1)

    @staticmethod
    def decode_rows(r, n):
        (b, three_c, p, a) = r.shape
        c = three_c // 3
        return r.reshape(b, 3, c, p, a).permute(0, 2, 3, 1, 4).reshape(b, c, 3 * p, a)[:, :, :n]

    def forward(self, x, mask, positions):
        (b, c, n, a) = x.shape
        p = (n + 2) // 3
        pad = 3 * p - n
        m = mask.to(x)
        u = (x + self.mlp(self.ln(x))) * m
        v = F.gelu(self.ln_mid(self.conv1(self.ln_conv(u) * m))) * m
        h = (u + self.conv2(v) * m) * m
        mp = F.pad(m, (0, 0, 0, pad))
        hp = F.pad(h, (0, 0, 0, pad))
        live = F.max_pool2d(mp, (3, 5), stride=(3, 1), padding=(0, 2))[:, 0] > 0
        t = (self.patch(hp) + self.mask_embed(mp) + positions) * live[:, None]
        z = t.permute(0, 3, 2, 1).reshape(b * a, p, self.D)
        tm = live.permute(0, 2, 1).reshape(b * a, p)
        for layer in self.vertical:
            z = layer(z, tm)
        t = z.reshape(b, a, p, self.D).permute(0, 3, 2, 1)
        return (h + self.decode_rows(self.decode(t), n)) * m

class AngularNAV(nn.Module):
    input_schema = 'source10,evidence10,echo_bin_fraction,echo_group_fraction,slot_fraction'

    def __init__(self, c):
        super().__init__()
        self.c = c
        self.stem = nn.Sequential(nn.Conv2d(23, c.hidden, 1), ChannelLN(c.hidden), nn.GELU(), nn.Conv2d(c.hidden, c.hidden, 1))
        self.position = nn.Sequential(nn.Conv2d(4, c.token_dim, 1), nn.GELU(), nn.Conv2d(c.token_dim, c.token_dim, 1))
        self.blocks = nn.ModuleList([NAVBlock(c) for _ in range(c.blocks)])
        self.head = nn.Sequential(ChannelLN(c.hidden), nn.Conv2d(c.hidden, c.hidden, 1), nn.GELU(), nn.Conv2d(c.hidden, 1, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def parameter_groups(self):
        return dict(Theta=list(self.parameters()))

    def forward(self, source, evidence, vfov, hfov, range_max):
        p0 = source.base_phi
        (b, a, n) = p0.shape

        def scalar(x):
            return torch.as_tensor(x, device=p0.device, dtype=p0.dtype).reshape(-1, 1, 1).expand(b, 1, 1)
        (vf, hf, rm) = map(scalar, (vfov, hfov, range_max))
        theta = source.theta_rad
        valid = source.source_valid
        slot = torch.linspace(-1, 1, n, device=p0.device, dtype=p0.dtype)[None, None].expand_as(p0)
        echo_bin = source.echo_bin.to(p0)
        echo_group = source.echo_group_id.to(p0)
        src = torch.stack((source.range_m / rm, source.base_weight, source.budget, valid.to(p0), theta / hf, p0 / vf, theta.sin(), theta.cos(), p0.sin(), p0.cos(), echo_bin / echo_bin.amax(-1, keepdim=True).clamp_min(1), echo_group / echo_group.amax(-1, keepdim=True).clamp_min(1), slot), 1)
        evidence0 = sample_phi(evidence, p0, vf)
        m = valid.transpose(1, 2)[:, None]
        x = self.stem(torch.cat((src, evidence0), 1).transpose(2, 3)) * m
        pad = 3 * ((n + 2) // 3) - n
        geom = torch.stack((theta / hf, p0 / vf, vf.expand_as(p0), hf.expand_as(p0)), 1).transpose(2, 3)
        gm = F.pad(m.to(x), (0, 0, 0, pad))
        gp = F.pad(geom * m, (0, 0, 0, pad))
        count = F.avg_pool2d(gm, (3, 1), stride=(3, 1)) * 3
        mean = F.avg_pool2d(gp, (3, 1), stride=(3, 1)) * 3 / count.clamp_min(1)
        pos = self.position(mean) * (count > 0)
        for block in self.blocks:
            x = block(x, m, pos)
        raw = self.head(x)[:, 0].transpose(1, 2) * valid
        requested = vf * raw.tanh() * valid
        proposed = p0 + requested
        phi = torch.where(valid, proposed.clamp(-vf / 2, vf / 2), p0)
        return SimpleNamespace(phi0=p0, raw=raw, feature=x, delta_requested=requested, delta_applied=phi - p0, phi_proposed=proposed, phi=phi, boundary_clipped=valid & (phi != proposed), source_metadata=source)
