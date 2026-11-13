from __future__ import annotations
from dataclasses import dataclass
from torch import Tensor

@dataclass
class FrontendResult:
    d0: Tensor
    relative: Tensor
    visual_reliability: Tensor
    boundary: Tensor
    scale: Tensor
    scale_valid: Tensor

@dataclass
class SourceBatch:
    range_m: Tensor
    theta_rad: Tensor
    q: Tensor
    base_phi: Tensor
    base_weight: Tensor
    budget: Tensor
    source_id: Tensor
    echo_bin: Tensor
    echo_group_id: Tensor
    original_slot: Tensor
    source_valid: Tensor
    locked_mask: Tensor
    unrepresented_budget: Tensor

    @property
    def padding_mask(self):
        return ~self.source_valid

    @property
    def movable(self):
        return self.source_valid & ~self.locked_mask

@dataclass
class ProjectionResult:
    uv: Tensor
    points_camera: Tensor
    radial: Tensor
    z: Tensor
    physical_valid: Tensor
    in_roi: Tensor
    reference_valid: Tensor
    d0_sample: Tensor
    reliability: Tensor
    confidence: Tensor

@dataclass
class RenderBatch:
    batch: Tensor
    bearing: Tensor
    segment: Tensor
    endpoint_source: Tensor
    endpoint_echo: Tensor
    t: Tensor
    range_m: Tensor
    phi: Tensor
    uv: Tensor
    radial: Tensor
    z: Tensor
    quality: Tensor
    endpoint_budget: Tensor
    valid: Tensor
    unresolved: int
    over_budget: int
    coverage_rejected: Tensor | None = None

    @property
    def weight(self):
        return self.endpoint_budget.sum(-1)

@dataclass
class CollisionResult:
    batch: Tensor
    uv: Tensor
    radial: Tensor
    weight: Tensor
    anchor_index: Tensor
    rejected: Tensor
    ambiguous: Tensor
    modes: Tensor
    independent_echoes: Tensor
    retained_budget: Tensor
    out_of_roi_budget: Tensor
    occluded_budget: Tensor
    rejected_budget: Tensor
    mode_radial: Tensor | None = None
    mode_weight: Tensor | None = None
    mode_variance: Tensor | None = None
    mode_quality: Tensor | None = None
    mode_echo_count: Tensor | None = None
    coverage_rejected_budget: Tensor | None = None

@dataclass
class FillResult:
    depth: Tensor
    residual: Tensor
    supported: Tensor
    filled: Tensor
    d0_only: Tensor
    distance: Tensor
    solver: dict
