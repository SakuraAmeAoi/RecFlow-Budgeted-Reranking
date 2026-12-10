"""RecFlow Top-3 逐请求指标。使用相同候选和同一长观看评价标签。"""

import numpy as np

WEIGHTS = 1.0 / np.log2(np.arange(3) + 2)


def _selected(order, labels):
    if order.ndim != 2 or order.shape[1] != min(3, labels.shape[1]) or labels.shape[0] != order.shape[0]:
        raise ValueError("Use exactly min(3, candidate count) indices per request")
    if ((order < 0) | (order >= labels.shape[1])).any() or (np.diff(np.sort(order, axis=1), axis=1) == 0).any():
        raise ValueError("Duplicate or out-of-pool selection")
    return np.take_along_axis(labels, order, axis=1)


def distinct_known(values):
    positive = values > 0
    for j in range(1, values.shape[1]):
        positive[:, j] &= (values[:, :j] != values[:, j, None]).all(axis=1)
    return positive.sum(axis=1)


def measure(order, labels, category, author):
    y = _selected(order, labels)
    if not np.isin(labels, (0, 1)).all():
        raise ValueError("Expected only observed, binary outcomes")
    c = np.take_along_axis(category, order, axis=1)
    a = np.take_along_axis(author, order, axis=1)
    w = WEIGHTS[:order.shape[1]]
    idcg = (np.arange(len(w)) < labels.sum(axis=1, keepdims=True)) @ w
    ndcg = np.divide(y @ w, idcg, out=np.full(len(y), np.nan), where=idcg > 0)
    first, second = np.triu_indices(order.shape[1], k=1)
    known = (a[:, first] > 0) & (a[:, second] > 0)
    return {
        "long_view_categories": distinct_known(np.where(y, c, 0)),
        "long_views": y.sum(axis=1),
        "ndcg3": ndcg,
        "category_coverage": distinct_known(c),
        "same_author_pairs": ((a[:, first] == a[:, second]) & known).sum(axis=1),
        "known_author_pairs": known.sum(axis=1),
    }


def prediction_loss(order, original, score, tolerance=1e-12):
    if not np.isfinite(score).all() or ((score < 0) | (score > 1)).any():
        raise ValueError("Expected finite probabilities from the frozen scoring model")
    w = WEIGHTS[:order.shape[1]]
    base = _selected(original, score) @ w
    got = _selected(order, score) @ w
    if (got > base + tolerance).any():
        raise ValueError("Original is expected to maximize predicted utility")
    return np.divide(np.maximum(base - got, 0), base, out=np.zeros(len(base)), where=base > 0)
