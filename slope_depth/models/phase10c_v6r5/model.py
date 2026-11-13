from types import SimpleNamespace
from pathlib import Path
import hashlib
import torch
from torch import nn
from .config import Phase10CV6R5Config
from .network import AngularNAV
from ..phase10c_v6r3.angular_inputs import angular_evidence
from ..phase9g.frontend import FrozenFrontend
from ..phase9g.supported_surface import sample_sources
from ..phase9g.config import Phase9GConfig
from ..phase9g.projection import project
from ..phase9g.anchors import pack_sources
from ..phase9g.collisions import select_modes
from ..phase9g.filling import fill

def state_hash(state):
    h = hashlib.sha256()
    for (k, v) in sorted(state.items()):
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

class Phase10CV6R5Model(nn.Module):

    def __init__(self, config, dav3_checkpoint=None, *, frontend=None):
        super().__init__()
        self.config = config if isinstance(config, Phase10CV6R5Config) else Phase10CV6R5Config.from_dict(config)
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        c = self.config
        self.frontend = frontend if frontend is not None else FrozenFrontend(dav3_checkpoint, c.theta_sign)
        self.frontend.requires_grad_(False).eval()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(c.module_seed)
            self.network = AngularNAV(c)
        self.initialization_sha256 = state_hash(self.network.state_dict())
        self.frontend_hash = hashlib.sha256(Path(dav3_checkpoint).read_bytes()).hexdigest() if dav3_checkpoint else 'injected'
        self.fill_config = Phase9GConfig(variant='BASE_FILL', n_source=c.n_source, render_mode='sources', consumer=c.consumer, stage='joint', radius=c.radius, theta_sign=c.theta_sign)

    def train(self, mode=True):
        super().train(mode)
        self.frontend.eval()
        return self

    def parameter_groups(self):
        return self.network.parameter_groups()

    def frozen_checkpoint_prefixes(self):
        return ('frontend.',)

    def reproducibility_metadata(self):
        return dict(phase10c_v6r5=self.config.metadata(), initialization_sha256=self.initialization_sha256, frontend_sha256=self.frontend_hash, depth_definition='camera_radial_meters', gt_forward=False, arithmetic='fp32_no_tf32_and_fp64_finite_ray_query', source_contract='range/theta/source_id/echo_bin/echo_group/budget immutable', rules_version='r5.keep_shape_density.v1', network='whole_map_NAV_9_columns_per_block', input_schema=self.network.input_schema, patch_kernel=[3, 5], patch_stride=[3, 1], stages=1, angle_outputs=1)

    def consume(self, s, phi, frontend, inputs):
        p = project(s.range_m, s.theta_rad, phi, s.source_valid, inputs['K_crop'], inputs['T_cam_from_sonar'], frontend)
        render = pack_sources(s, SimpleNamespace(phi=phi), p, self.fill_config)
        col = select_modes(render, phi.shape[0], inputs['rgb_crop'].shape[-2:], self.fill_config)
        f = fill(col, frontend, inputs['rgb_crop'], self.fill_config)
        return SimpleNamespace(depth=f.depth, projection=p, rendered=render, collision=col, fill=f)

    def forward(self, *, rgb_crop, rgb_full, sonar, K_crop, T_cam_from_sonar, range_max_m, hfov_rad, vfov_rad, crop_box_xyxy, return_aux=False):
        inputs = dict(rgb_crop=rgb_crop, rgb_full=rgb_full, sonar=sonar, K_crop=K_crop, T_cam_from_sonar=T_cam_from_sonar, range_max_m=range_max_m, hfov_rad=hfov_rad, vfov_rad=vfov_rad, crop_box_xyxy=crop_box_xyxy)
        c = self.config
        front = self.frontend(**inputs)
        sources = sample_sources(sonar, range_max_m, hfov_rad, vfov_rad, c.n_source, c.theta_sign)
        evidence = angular_evidence(front, rgb_crop, K_crop, T_cam_from_sonar, hfov_rad, vfov_rad, sonar.shape[-1], c.h_phi, c.theta_sign, c.range_max_m)
        prediction = self.network(sources, evidence, vfov_rad, hfov_rad, range_max_m)
        final_phi = prediction.phi
        final = self.consume(sources, final_phi, front, inputs)
        output = dict(depth=final.depth, coarse_depth=front.d0)
        if self.training or return_aux:
            output['phase10c_v6r5_aux'] = SimpleNamespace(model=self, sources=sources, frontend=front, inputs=inputs, evidence=evidence, prediction=prediction, final=final)
        return output
