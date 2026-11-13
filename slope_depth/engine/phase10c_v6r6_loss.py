from types import SimpleNamespace
from torch.nn import functional as F
from .phase10c_v6r5_loss import loss_components as r5_components, compose as r5_compose
from .phase10c_v6r6_targets import source_labels

def classification_loss(logits, label, known, budget):
    weights = (budget * known).detach()
    loss = (weights * F.binary_cross_entropy_with_logits(logits, label.to(logits), reduction='none')).sum() / weights.sum().clamp_min(1e-12)
    return loss

def loss_components(result):
    aux = result.aux['phase10c_v6r6_aux']
    c = aux.model.config
    proxy = SimpleNamespace(aux={'phase10c_v6r5_aux': aux}, target=result.target, valid_mask=result.valid_mask, prediction=result.prediction)
    terms = r5_components(proxy)
    envelope = aux.model.outlier_cache.get_batch(aux, result.target, result.valid_mask, c)
    (label, known) = source_labels(envelope, aux.sources, c.outlier_margin_m)
    terms['outlier'] = classification_loss(aux.prediction.outlier_logits, label, known, aux.sources.budget)
    b = aux.sources.budget.detach()
    valid = aux.sources.source_valid
    predicted = aux.prediction.outlier_prob.detach() >= c.outlier_threshold
    aux.rule_stats.update(outlier_known_budget=float((b * known).sum()), outlier_positive_budget=float((b * known * label).sum()), outlier_unknown_budget=float((b * valid * ~known).sum()), outlier_rejected_budget=float(aux.final.outlier_rejected_budget), outlier_false_positive_budget=float((b * known * (label == 0) * predicted).sum()), outlier_true_positive_budget=float((b * known * (label == 1) * predicted).sum()), outlier_probability_mean=float((b * valid * aux.prediction.outlier_prob.detach()).sum() / (b * valid).sum().clamp_min(1e-12)), outlier_warmup=aux.model.outlier_warmup, outlier_margin_m=c.outlier_margin_m, outlier_threshold=c.outlier_threshold, lambda_outlier=c.lambda_outlier, outlier_empty_supervision=not bool(known.any()))
    aux.loss_tensors = terms
    return terms

def compose(terms, c, warmup=False):
    return (terms['depth'] * 0 if warmup else r5_compose(terms, c)) + c.lambda_outlier * terms['outlier']
