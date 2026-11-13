import hashlib, json, pickle, zlib
from .phase10c_v6r3_target_cpu import array

def input_digest(aux, target, valid, bi, c):
    h = hashlib.sha256()

    def add(name, value):
        v = array(value)
        h.update(name.encode())
        h.update(str((v.shape, v.dtype.str)).encode())
        h.update(v.tobytes())
    for k in ('K_crop', 'T_cam_from_sonar', 'range_max_m', 'hfov_rad', 'vfov_rad'):
        add(k, aux.inputs[k][bi])
    h.update(str(tuple(aux.inputs['sonar'].shape[-2:])).encode())
    for k in ('range_m', 'theta_rad', 'base_phi', 'budget', 'source_valid', 'source_id', 'echo_bin', 'echo_group_id'):
        add(k, getattr(aux.sources, k)[bi])
    if c.geometry_reference == 'GT':
        add('GT', target[bi])
        add('GT_valid', valid[bi])
    else:
        for k in ('d0', 'scale_valid', 'visual_reliability'):
            add('frozen_' + k, getattr(aux.frontend, k)[bi])
    return h.hexdigest()
