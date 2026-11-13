import math
from ..phase10c_v6r5.config import Phase10CV6R5Config

class Phase10CV6R6Config(Phase10CV6R5Config):
    defaults = dict(Phase10CV6R5Config.defaults, schema='phase10c.nav.v6r6.v1', lambda1=0.0, lambda2=1.0, lambda3=0.0, outlier_blocks=3, outlier_seed=20261030, outlier_margin_m=0.1, outlier_threshold=0.9, outlier_prior=0.1, lambda_outlier=1.0, outlier_warmup_steps=64, outlier_filter=True)

    def __init__(self, **options):
        super().__init__(**options)
        if not isinstance(self.outlier_blocks, int) or self.outlier_blocks < 1:
            raise ValueError('outlier_blocks')
        if not isinstance(self.outlier_seed, int):
            raise ValueError('outlier_seed')
        if not isinstance(self.outlier_warmup_steps, int) or self.outlier_warmup_steps < 0:
            raise ValueError('outlier_warmup_steps')
        for key in ('outlier_threshold', 'outlier_prior'):
            if not math.isfinite(getattr(self, key)) or not 0 < getattr(self, key) < 1:
                raise ValueError(key)
        for key in ('lambda_outlier', 'outlier_margin_m'):
            if not math.isfinite(getattr(self, key)) or getattr(self, key) <= 0:
                raise ValueError(key)
        if not isinstance(self.outlier_filter, bool):
            raise ValueError('outlier_filter')
