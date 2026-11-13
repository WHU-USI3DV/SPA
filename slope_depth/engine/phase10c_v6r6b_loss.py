from types import SimpleNamespace
from .phase10c_v6r6_loss import loss_components as r6_components, compose

def loss_components(result):
    aux = result.aux['phase10c_v6r6b_aux']
    proxy = SimpleNamespace(aux={'phase10c_v6r6_aux': aux}, target=result.target, valid_mask=result.valid_mask, prediction=result.prediction)
    return r6_components(proxy)

def compute_loss(result):
    aux = result.aux['phase10c_v6r6b_aux']
    return compose(loss_components(result), aux.model.config, aux.model.outlier_warmup)
