from copy import deepcopy
import math

class Phase10CV6R5Config:
    defaults = dict(schema='phase10c.nav.v6r5.v1', experiment='DG', n_source=33, h_phi=33, hidden=96, token_dim=96, heads=4, blocks=3, vertical_layers=1, dropout=0.0, theta_sign=1.0, consumer='bilateral', radius=8, range_max_m=5.0, module_seed=20261023, geometry_reference='GT', boundary_m=0.1, tau_keep_m=0.03, tau_free_m=0.3, amplitude_floor_m=0.03, density_kappa=0.25, lambda1=1.0, lambda2=1.0, lambda3=0.01, support_restore=1.0)

    def __init__(self, **options):
        unknown = set(options) - set(self.defaults)
        if unknown:
            raise ValueError('unknown r5 options: ' + str(sorted(unknown)))
        values = deepcopy(self.defaults)
        values.update(options)
        if values['schema'] != self.defaults['schema'] or values['experiment'] not in ('D', 'DG'):
            raise ValueError('r5 schema/experiment')
        for k in ('hidden', 'token_dim', 'heads', 'blocks', 'vertical_layers', 'n_source', 'h_phi'):
            if not isinstance(values[k], int) or values[k] < 1:
                raise ValueError(k)
        if values['token_dim'] % values['heads']:
            raise ValueError('head dimension')
        for k in ('tau_keep_m', 'tau_free_m', 'support_restore', 'boundary_m'):
            if not math.isfinite(values[k]) or values[k] <= 0:
                raise ValueError(k)
        for k in ('amplitude_floor_m', 'lambda1', 'lambda2', 'lambda3'):
            if not math.isfinite(values[k]) or values[k] < 0:
                raise ValueError(k)
        if not 0 < values['density_kappa'] < 1 or values['tau_keep_m'] >= values['tau_free_m']:
            raise ValueError('rule scales')
        if values['dropout'] != 0 or values['consumer'] != 'bilateral' or values['geometry_reference'] != 'GT':
            raise ValueError('r5 frozen consumer/reference/dropout')
        self.__dict__.update(values)

    @property
    def depth_enabled(self):
        return True

    @property
    def rules_enabled(self):
        return self.experiment == 'DG'

    @classmethod
    def from_dict(cls, values):
        return cls(**values)

    def metadata(self):
        return {k: deepcopy(getattr(self, k)) for k in self.defaults}
