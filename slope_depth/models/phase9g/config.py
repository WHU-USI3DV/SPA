from __future__ import annotations
from dataclasses import asdict, dataclass, fields
import math
VERSIONS = dict(network='phase9g.vertical_vit.timm_columns.v2', source='phase9g.source.stable_cdf.v1', scale='phase9g.scale.e01_fixed33.v1', coverage='phase9g.coverage.seven.v1', ratio='phase9g.ratio.half_density.v1', order='phase9g.order.v1', render='phase9g.render.branch_budget.v2', collision='phase9g.collision.modes.v1', targets='phase9g.targets.multistart_audit.v2', loss='phase9g.loss.v1', reversal='target_rank_source_reversal.v1')

@dataclass(frozen=True)
class Phase9GConfig:
    schema: str = 'phase9g.model.v1'
    variant: str = 'CRO'
    n_source: int = 33
    n_control: int = 8
    n_render: int = 68
    render_mode: str = 'adaptive'
    consumer: str = 'bilateral'
    module_seed: int = 20261013
    theta_sign: float = 1.0
    dim: int = 96
    heads: int = 4
    shared_blocks: int = 4
    branch_blocks: int = 2
    mlp_ratio: float = 2.0
    qkv_bias: bool = True
    delta_bound: float = 1.0
    tau_start: float = 1.0
    tau_end: float = 0.25
    tau_steps: int = 1000
    sinkhorn_iterations: int = 20
    sinkhorn_tolerance: float = 0.001
    bearing_chunk: int = 16
    max_gap_px: float = 1.0
    subdivision_levels: int = 6
    range_jump_m: float = 0.1
    mode_absolute_m: float = 0.05
    mode_relative: float = 0.05
    mode_quality: float = 0.25
    max_modes: int = 3
    coverage_min_quality: float = 0.05
    max_support_loss: float = 0.25
    radius: int = 8
    spatial_sigma: float = 4.0
    color_sigma: float = 0.1
    depth_sigma: float = 0.1
    depth_edge_log: float = 0.2
    reliable_edge: float = 0.5
    mass_scale: float = 1.0
    residual_cap: float = math.log(2.0)
    residual_bound_log: float = math.log(2.0)
    wls_lambda: float = 1.0
    mu_min: float = 0.01
    cg_iterations: int = 100
    cg_tolerance: float = 1e-05
    stage: str = 'heads'
    counterexample: bool = False
    calibration_status: str = 'pending'
    calibration_sha256: str = ''
    calibration_identity: str = 'per_sample_input_K_T_v1'
    depth_definition: str = 'camera_radial_m'
    coverage_mode: str = 'seven_interval'
    coverage_threshold: float = 0.5
    coverage_supervision: str = 'gt_range'
    coverage_range_m: float = 5.0
    pseudo_min_confidence: float = 0.5
    pseudo_margin_m: float = 0.25
    phase10c_elevation: bool = False
    phase10c_fill_contract: str = 'phase9g'
    phase10c_order_contract: str = 'sinkhorn'

    def __post_init__(self):
        if self.schema != 'phase9g.model.v1' or self.n_control != 8 or self.depth_definition != 'camera_radial_m':
            raise ValueError('unsupported Phase9G schema/control/depth contract')
        if self.variant not in {'D0', 'BASE_FILL', 'IDENTITY_COMPUTE', 'C', 'R', 'O', 'O_MLP', 'CRO', 'CO', 'RES'}:
            raise ValueError('unknown Phase9G variant')
        if self.coverage_mode not in {'seven_interval', 'range_mask'} or self.coverage_supervision not in {'gt_range', 'd0_pseudo'}:
            raise ValueError('unknown coverage contract')
        if self.phase10c_fill_contract not in {'phase9g', 'phase10c.v3.consumer.phase9g_bilateral_log_residual.v1'}:
            raise ValueError('unknown Phase10C fill contract')
        if self.phase10c_order_contract not in {'sinkhorn', 'direct_rank'}:
            raise ValueError('unknown Phase10C order contract')
        if self.coverage_mode == 'range_mask' and self.variant not in {'C', 'O', 'CO', 'RES', 'BASE_FILL', 'D0'}:
            raise ValueError('Phase9R C/O round explicitly bans R and legacy variants')
        if self.variant == 'RES' and (self.coverage_mode != 'range_mask' or self.render_mode != 'sources' or self.stage != 'joint'):
            raise ValueError('RES requires source-only range-mask infrastructure and joint depth training')
        if self.variant == 'CO' and self.coverage_mode != 'range_mask' and (not self.phase10c_elevation):
            raise ValueError('CO requires range-mask unless Phase10C elevation mode is explicit')
        if not 0 < self.coverage_threshold < 1 or not 0 <= self.pseudo_min_confidence <= 1:
            raise ValueError('invalid coverage probability')
        if not math.isfinite(self.coverage_range_m) or self.coverage_range_m <= 0 or (not math.isfinite(self.pseudo_margin_m)) or (self.pseudo_margin_m < 0):
            raise ValueError('invalid coverage range/margin')
        if self.consumer not in {'d0', 'nearest', 'bilateral', 'wls', 'legacy'} or self.render_mode not in {'adaptive', 'fixed', 'sources'}:
            raise ValueError('unknown consumer/renderer')
        if self.stage not in {'heads', 'joint'} or self.calibration_status not in {'pending', 'frozen'}:
            raise ValueError('unknown training/calibration stage')
        counts = ('n_source', 'n_render', 'dim', 'heads', 'shared_blocks', 'branch_blocks', 'module_seed', 'tau_steps', 'sinkhorn_iterations', 'bearing_chunk', 'subdivision_levels', 'radius', 'cg_iterations')
        if any((type(getattr(self, k)) is not int or getattr(self, k) < (0 if k in {'n_source', 'module_seed'} else 1) for k in counts)):
            raise ValueError('invalid integer budget')
        if self.dim % self.heads or self.max_modes != 3 or self.theta_sign not in {-1.0, 1.0}:
            raise ValueError('invalid network/geometry dimensions')
        positive = ('mlp_ratio', 'delta_bound', 'tau_start', 'tau_end', 'sinkhorn_tolerance', 'max_gap_px', 'range_jump_m', 'mode_absolute_m', 'mode_relative', 'spatial_sigma', 'color_sigma', 'depth_sigma', 'mass_scale', 'residual_cap', 'residual_bound_log', 'mu_min', 'cg_tolerance')
        if any((not math.isfinite(getattr(self, k)) or getattr(self, k) <= 0 for k in positive)):
            raise ValueError('positive finite scales required')
        for k in ('mode_quality', 'coverage_min_quality', 'max_support_loss', 'reliable_edge'):
            if not 0 <= getattr(self, k) <= 1:
                raise ValueError('invalid probability threshold')
        if self.wls_lambda < 0 or not math.isfinite(self.wls_lambda) or self.subdivision_levels > 6:
            raise ValueError('invalid WLS/subdivision budget')
        if type(self.counterexample) is not bool or (self.counterexample and self.variant not in {'O', 'O_MLP', 'CRO', 'CO'}):
            raise ValueError('v1 supports only explicitly isolated O reversal')
        if type(self.qkv_bias) is not bool:
            raise ValueError('qkv_bias must be boolean')
        if self.calibration_status == 'frozen' and len(self.calibration_sha256) != 64:
            raise ValueError('frozen calibration requires identity')

    @classmethod
    def from_dict(cls, value):
        if not isinstance(value, dict) or value.get('schema') != 'phase9g.model.v1':
            raise ValueError('explicit Phase9G schema required')
        if set(value) - {f.name for f in fields(cls)}:
            raise ValueError('unknown Phase9G options')
        return cls(**value)

    def metadata(self):
        options = asdict(self)
        fill_version = 'phase10c.v3.consumer.phase9g_bilateral_log_residual.v1' if self.phase10c_fill_contract != 'phase9g' else 'phase9g.fill.' + self.consumer + '.v1'
        versions = dict(VERSIONS, fill=fill_version)
        if self.coverage_mode == 'range_mask':
            versions.update(coverage='phase9r.coverage.range_mask.v1', ratio='disabled', targets='phase9r.targets.partial_order.v1', loss='phase9r.loss.co.v1')
        else:
            for key in ('coverage_mode', 'coverage_threshold', 'coverage_supervision', 'coverage_range_m', 'pseudo_min_confidence', 'pseudo_margin_m'):
                options.pop(key)
        if self.render_mode == 'sources':
            versions.update(render='phase9g.projection.sources_only.v1')
            if self.coverage_mode == 'range_mask':
                versions.update(coverage='phase9g.coverage.range_mask.hard_residual_st.v1')
        if self.variant == 'RES':
            versions.update(coverage='disabled', order='disabled', targets='disabled', reversal='disabled', residual='phase9g.residual.fixed_uv_logradial.v1', loss='phase9g.loss.res_depth_only.v1')
        else:
            options.pop('residual_bound_log')
        if self.phase10c_order_contract == 'direct_rank':
            versions['order'] = 'phase9g.order.direct_rank.v1'
        return dict(options=options, versions=versions)

    def enabled(self, head):
        return self.variant == 'CRO' or self.variant == head or (self.variant == 'CO' and head in 'CO') or (head == 'O' and self.variant == 'O_MLP')

    @property
    def eval_only(self):
        return self.variant in {'D0', 'BASE_FILL', 'IDENTITY_COMPUTE'}
