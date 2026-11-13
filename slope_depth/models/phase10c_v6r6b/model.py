import torch
from .config import Phase10CV6R6BConfig
from .network import AngleConditionedNAV
from ..phase10c_v6r6.model import Phase10CV6R6Model
from ..phase10c_v6r5.model import Phase10CV6R5Model, state_hash

class Phase10CV6R6BModel(Phase10CV6R6Model):

    def __init__(self, config, dav3_checkpoint=None, *, frontend=None):
        c = config if isinstance(config, Phase10CV6R6BConfig) else Phase10CV6R6BConfig(**config)
        Phase10CV6R5Model.__init__(self, c, dav3_checkpoint, frontend=frontend)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(c.module_seed)
            self.network = AngleConditionedNAV(c)
        self.initialization_sha256 = state_hash(self.network.state_dict())
        self.assignment_step = 0

    def set_assignment_step(self, step):
        self.assignment_step = int(step)
        warm = self.assignment_step < self.config.outlier_warmup_steps
        for (name, p) in self.network.named_parameters():
            p.requires_grad_(not warm or name.startswith('outlier_'))

    def reproducibility_metadata(self):
        m = super().reproducibility_metadata()
        m.pop('phase10c_v6r6')
        m.update(phase10c_v6r6b=self.config.metadata(), architecture='separate_23_24_stems_angle_raw_conditioned_dual_3_NAV', angle_condition='raw_pre_tanh_pre_FOV_no_detach', position_encoding='independent_learned_nominal_geometry')
        return m

    def forward(self, **inputs):
        out = super().forward(**inputs)
        if 'phase10c_v6r6_aux' in out:
            out['phase10c_v6r6b_aux'] = out.pop('phase10c_v6r6_aux')
        return out
