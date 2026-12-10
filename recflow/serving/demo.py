"""Explain one simulated request with the same GBDT and budget policy as the benchmark."""

import argparse
import json

import numpy as np
from threadpoolctl import threadpool_limits

from recflow.evaluation.metrics import WEIGHTS, prediction_loss
from recflow.models.swap_heads import fit_heads
from recflow.rerank.swap import FEATURE_NAMES, decide, enumerate_actions, estimate, outcomes, resulting_order


def action_batch(probability, category, author):
    count, width = probability.shape
    logits = np.log(probability / (1 - probability))
    dense = np.zeros((count, width, 12), dtype=np.float32)
    encoded = np.zeros((count, width, 4), dtype=np.int32)
    encoded[..., 3] = category
    history = np.zeros((count, 20, 3), dtype=np.int32)
    return enumerate_actions(logits, probability, category, author, dense, encoded, history, .015)


def fit_demo_heads():
    rng = np.random.default_rng(42)
    count = 2500
    probability = np.sort(rng.uniform(.57, .66, size=(count, 5)), axis=1)[:, ::-1]
    category = rng.integers(1, 6, size=(count, 5))
    author = rng.integers(1, 10, size=(count, 5))
    batch = action_batch(probability, category, author)
    # In this synthetic population, users often finish a new category and skip redundant ones.
    seen = (category[:, :, None] == category[:, None, :]) & np.tril(np.ones((5, 5), bool), -1)
    duplicate = seen.any(axis=2)
    y = (rng.random(category.shape) < np.where(duplicate, .12, .76)).astype(np.int8)
    category_delta, long_view_delta, _, _ = outcomes(batch, y, category)
    keep = batch.feasible
    return fit_heads(batch.features[keep], category_delta[keep], long_view_delta[keep],
                     params={"max_iter": 60, "max_leaf_nodes": 15, "min_samples_leaf": 40,
                             "l2_regularization": 2}, seed=42)


def explain(heads, probabilities, categories, authors):
    p, c, author = (np.asarray([values]) for values in (probabilities, categories, authors))
    actions = action_batch(p, c, author)
    estimated = estimate(actions, heads)
    picks = decide(actions, estimated, min_gain=.01, risk_penalty=0., risk_cap=.3)
    selected = resulting_order(actions, picks)
    loss = prediction_loss(selected, actions.base, p)[0]
    idx = int(picks[0])
    reasons = []
    for j, slot in enumerate(actions.slot):
        row = {
            "slot": int(slot + 1), "from_video": int(actions.outgoing[0, j] + 1),
            "to_video": int(actions.incoming[0, j] + 1), "allowed_by_budget": bool(actions.feasible[0, j]),
            "predicted_loss_ratio": float(actions.loss[0, j]),
        }
        if actions.feasible[0, j]:
            row.update({key: float(value[0, j]) for key, value in estimated.items()})
            row["known_category_change"] = int(actions.features[0, j, FEATURE_NAMES.index("category_coverage_change")])
        reasons.append(row)
    return {
        "source": "synthetic",
        "original": (actions.base[0] + 1).tolist(),
        "reranked": (selected[0] + 1).tolist(),
        "original_utility": float(p[0, actions.base[0]] @ WEIGHTS),
        "reranked_utility": float(p[0, selected[0]] @ WEIGHTS),
        "predicted_loss_ratio": float(loss), "budget": .015,
        "reason": "SWAP_SELECTED" if idx >= 0 else (
            "NO_SWAP_WITHIN_BUDGET" if not actions.feasible.any() else "GAIN_OR_RISK_GATE"),
        "considered": reasons,
    }


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    with threadpool_limits(limits=1):
        heads = fit_demo_heads()
        categories, authors = [1, 2, 1, 3, 2], [10, 20, 10, 30, 20]
        result = explain(heads, [.66, .64, .61, .604, .57], categories, authors)
        fallback = explain(heads, [.90, .81, .79, .45, .40], categories, authors)
    if (result["reason"] != "SWAP_SELECTED" or fallback["reason"] != "NO_SWAP_WITHIN_BUDGET"
            or result["original"][0] != result["reranked"][0] or result["predicted_loss_ratio"] > .015):
        raise RuntimeError("Synthetic swap or fallback check failed")
    print(json.dumps({"swap": result, "fallback": fallback}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
