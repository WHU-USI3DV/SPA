from dataclasses import replace
from types import SimpleNamespace
import torch
from .config import Phase10CV6R6Config
from .network import DualAngularNAV
from ..phase10c_v6r5.model import Phase10CV6R5Model, state_hash
from ..phase10c_v6r3.angular_inputs import angular_evidence
from ..phase9g.supported_surface import sample_sources

class Phase10CV6R6Model(Phase10CV6R5Model):

    def __init__(self, config, dav3_checkpoint=None, *, frontend=None):
        c = config if isinstance(config, Phase10CV6R6Config) else Phase10CV6R6Config(**config)
        super().__init__(c, dav3_checkpoint, frontend=frontend)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(c.module_seed)
            self.network = DualAngularNAV(c)
        self.initialization_sha256 = state_hash(self.network.state_dict())
        self.assignment_step = 0

    @property
    def outlier_warmup(self):
        return self.training and self.assignment_step < self.config.outlier_warmup_steps

    def set_assignment_step(self, step):
        self.assignment_step = int(step)
        warm = self.assignment_step < self.config.outlier_warmup_steps
        for (name, p) in self.network.named_parameters():
            p.requires_grad_(not warm or name.startswith(('outlier_blocks.', 'outlier_head.')))

    def reproducibility_metadata(self):
        return dict(phase10c_v6r6=self.config.metadata(), initialization_sha256=self.initialization_sha256, frontend_sha256=self.frontend_hash, gt_forward=False, depth_definition='camera_radial_meters', architecture='shared_stem_dual_3_NAV', label_schema='phase10c.v6r6.range_envelope.v1', rules_version='r5.keep_shape_density.v1', consumer='hard_filter_before_projection', echo_pooling='budget_weighted_logit_per_bearing_bin', stages=1, angle_outputs=1)

    def consume_filtered(self, s, phi, front, inputs, keep):
        view = replace(s, source_valid=keep)
        result = super().consume(view, phi, front, inputs)
        result.keep = keep
        result.outlier_rejected_budget = (s.budget * (s.source_valid & ~keep)).sum().detach()
        result.original_budget = (s.budget * s.source_valid).sum().detach()
        result.depth = result.depth + phi.sum() * 0
        return result

    def forward(self, *, rgb_crop, rgb_full, sonar, K_crop, T_cam_from_sonar, range_max_m, hfov_rad, vfov_rad, crop_box_xyxy, return_aux=False):
        inputs = dict(rgb_crop=rgb_crop, rgb_full=rgb_full, sonar=sonar, K_crop=K_crop, T_cam_from_sonar=T_cam_from_sonar, range_max_m=range_max_m, hfov_rad=hfov_rad, vfov_rad=vfov_rad, crop_box_xyxy=crop_box_xyxy)
        c = self.config
        front = self.frontend(**inputs)
        s = sample_sources(sonar, range_max_m, hfov_rad, vfov_rad, c.n_source, c.theta_sign)
        evidence = angular_evidence(front, rgb_crop, K_crop, T_cam_from_sonar, hfov_rad, vfov_rad, sonar.shape[-1], c.h_phi, c.theta_sign, c.range_max_m)
        p = self.network(s, evidence, vfov_rad, hfov_rad, range_max_m)
        if not torch.isfinite(p.outlier_prob).all():
            raise FloatingPointError('nonfinite outlier probability')
        keep = s.source_valid
        if c.outlier_filter and (not self.outlier_warmup):
            keep = keep & (p.outlier_prob.detach() < c.outlier_threshold)
        final = self.consume_filtered(s, p.phi, front, inputs, keep)
        output = dict(depth=final.depth, coarse_depth=front.d0)
        if self.training or return_aux:
            output['phase10c_v6r6_aux'] = SimpleNamespace(model=self, sources=s, frontend=front, inputs=inputs, evidence=evidence, prediction=p, final=final)
        return output
