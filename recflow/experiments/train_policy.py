"""训练收益与风险模型，在前两个验证日选策略，最后一个验证日回放。"""

import argparse
from dataclasses import dataclass
from itertools import product
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from recflow.artifacts import file_sha256
from recflow.evaluation.metrics import measure, prediction_loss
from recflow.data.partitions import ROOT, load_day, require
from recflow.models.swap_heads import fit_heads
from recflow.rerank.swap import (FEATURE_NAMES, decide, enumerate_actions, estimate, outcomes,
                                resulting_order, simple_novelty)


BASELINE = ROOT / "runs/rankers/deepfm_42"
SOURCE = ROOT / "runs/partitions"
CACHE = ROOT / "runs/features"
CAP = .015
SELECT = ("2024-02-08", "2024-02-09")
CHECK = ("2024-02-10",)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)


@dataclass
class Batch:
    day: str
    actions: object
    users: np.ndarray
    requests: np.ndarray
    labels: np.ndarray
    category: np.ndarray
    author: np.ndarray
    probability: np.ndarray
    d_category: np.ndarray
    d_relevance: np.ndarray
    d_ndcg: np.ndarray
    ndcg_base: np.ndarray
    all_metadata: dict
    prediction: dict | None = None


def batches(day, record, origin, cache, fixed, *, cache_dir=CACHE, source_dir=SOURCE):
    item = cache["paths"][day]
    expected = "validation" if day in (*SELECT, *CHECK) else "train"
    require(item["role"] == expected and record["cache_day_sha256"] == item["sha256"], "Target/cache split changed")
    target, score = cache_dir / item["file"], origin / record["file"]
    require(file_sha256(target) == item["sha256"] and file_sha256(score) == record["sha256"], "Target/score hash mismatch")
    c = load_day(source_dir, fixed, day, ("candidates",))["candidates"]
    with np.load(target, allow_pickle=False) as inp, np.load(score, allow_pickle=False) as pred:
        ci, size, request, user, y = (inp[k] for k in ("candidate_index", "length", "request", "user", "labels"))
        d, enc, hist, lookup = (inp[k] for k in ("dense", "ids", "history", "lookup"))
        logit, p = pred["logit"], pred["probability"]
        require(np.array_equal(ci, pred["candidate_index"]) and np.array_equal(c["request_id"].to_numpy()[ci], request),
                "Candidate alignment failed")
    start = np.r_[0, np.flatnonzero(request[1:] != request[:-1]) + 1]
    require(np.array_equal(size[start], np.diff(np.r_[start, len(request)])), "Missing request members")
    cat, author, vid = (c[k].to_numpy()[ci] for k in ("category_level_one", "author_id", "video_id"))
    for n in (4, 5, 6):
        anchors = start[size[start] == n]
        ix = anchors[:, None] + np.arange(n)
        tags, creators = cat[ix], author[ix]
        actions = enumerate_actions(logit[ix], p[ix], tags, creators, d[ix], enc[ix], hist[lookup[anchors]], CAP)
        outcomes_all = outcomes(actions, y[ix], tags)
        yield Batch(day, actions, user[anchors], request[anchors], y[ix], tags, creators, p[ix],
                    *outcomes_all, all_metadata={"videos": vid[ix], "source_indices": ci[ix]})


def aggregate(parts):
    u, all_gains = map(np.concatenate, zip(*parts))
    rows = {}
    for i, name in enumerate(("long_view_categories", "long_views", "ndcg3")):
        z = all_gains[:, i]
        valid = np.isfinite(z)
        _, inv = np.unique(u[valid], return_inverse=True)
        v = np.bincount(inv, weights=z[valid]) / np.bincount(inv)
        error = v.std(ddof=1) / np.sqrt(len(v))
        rows[name] = {"equal_user": float(v.mean()), "request_mean": float(z[valid].mean()),
                      "users": len(v), "requests": int(valid.sum()), "normal_95pct_lower": float(v.mean() - 1.96 * error),
                      "normal_95pct_upper": float(v.mean() + 1.96 * error)}
    return rows, len(u)


def deltas(b, chosen):
    v = np.zeros((len(chosen), 3))
    keep = chosen >= 0
    at = chosen[keep]
    v[keep, 0] = b.d_category[keep, at]
    v[keep, 1] = b.d_relevance[keep, at]
    v[keep, 2] = b.d_ndcg[keep, at]
    v[~np.isfinite(b.ndcg_base), 2] = np.nan
    return v


def evaluate(parts, policy, detail=False):
    segments, changes, harm, good, utility_loss, worst = [], 0, 0, 0, 0., 0.
    for b in parts:
        pick = policy(b)
        v = deltas(b, pick)
        segments.append((b.users, v))
        if detail:
            changed = pick >= 0
            order = resulting_order(b.actions, pick)
            loss = prediction_loss(order, b.actions.base, b.probability)
            require((loss <= CAP + 1e-12).all(), "Prediction cap violated")
            require(np.array_equal(order[:, 0], b.actions.base[:, 0]), "Changed protected rank")
            observed = measure(order, b.labels, b.category, b.author)
            require(np.allclose(observed["ndcg3"] - b.ndcg_base, v[:, 2], equal_nan=True), "Rank gain mismatch")
            changes += int(changed.sum())
            harm += int((v[:, 1] < 0).sum())
            good += int((v[:, 1] > 0).sum())
            utility_loss += float(loss.sum())
            worst = max(worst, float(loss.max()))
    metrics, n = aggregate(segments)
    result = {"metrics": metrics, "requests": n}
    if detail:
        result.update(swaps=changes, swap_rate=changes / n, harmed_long_view_requests=harm, helped_long_view_requests=good,
                      max_predicted_loss=worst, mean_predicted_loss=utility_loss / n, budget_violations=0)
    return result


def selector(parts, margin_y, margin_n, settings=None):
    """只在 2/8–9 选择。用用户级正态下界做保守的开发期筛选。"""
    grid = []
    axes = settings if settings is not None else {
        "min_gain": (.01, .03, .06, .10, .15), "risk_penalty": (0., .5, 1.), "risk_cap": (.12, .20, .30)}
    for min_gain, risk_penalty, risk_cap in product(axes["min_gain"], axes["risk_penalty"], axes["risk_cap"]):
        prm = dict(min_gain=min_gain, risk_penalty=risk_penalty, risk_cap=risk_cap)
        result = evaluate(parts, lambda b: decide(b.actions, b.prediction, **prm))["metrics"]
        support = (result["long_views"]["normal_95pct_lower"] > -margin_y and
                   result["ndcg3"]["normal_95pct_lower"] > -margin_n and
                   result["long_view_categories"]["equal_user"] > 0)
        grid.append(dict(parameters=prm, metrics=result, passes=support))
    allowed = [r for r in grid if r["passes"]]
    winner = max(allowed, key=lambda r: (r["metrics"]["long_view_categories"]["equal_user"],
                                         r["metrics"]["long_views"]["equal_user"])) if allowed else None
    return winner["parameters"] if winner else None, grid


def explain(b, row, action):
    a = b.actions
    i = int(action)
    before = a.base[row].tolist()
    selected = before.copy()
    videos = b.all_metadata["videos"][row].tolist()
    why = {"request_id": int(b.requests[row]), "candidate_source_indices": b.all_metadata["source_indices"][row].tolist(),
           "original_video_ids": [videos[j] for j in before], "budget": CAP}
    if i < 0:
        why["reason"] = "NO_FEASIBLE_SWAP" if not a.feasible[row].any() else "FALLBACK_TO_BASELINE"
    else:
        slot, inc = int(a.slot[i]), int(a.incoming[row, i])
        selected[slot] = inc
        why.update(reason="PREDICTED_GAIN_AND_RISK_PASS", position=slot + 1, out_video=videos[before[slot]], in_video=videos[inc],
                   predicted_loss=float(a.loss[row, i]),
                   rationale_features=dict(zip(FEATURE_NAMES, map(float, a.features[row, i]))),
                   **{key: float(v[row, i]) for key, v in b.prediction.items()})
    why["selected_video_ids"] = [videos[j] for j in selected]
    return why


def smoke():
    z = np.array([[.8, .7, .6, .59], [.8, .7, .6, .01]])
    col = np.tile([1, 1, 2, 3], (2, 1))
    a = enumerate_actions(z, z, col, col, np.zeros((2, 4, 12)), np.zeros((2, 4, 4), int), np.zeros((2, 20, 3), int))
    expected = {"category_gain": np.ones(a.loss.shape), "long_view_gain": np.ones(a.loss.shape),
                "long_view_risk": np.zeros(a.loss.shape)}
    action = decide(a, expected, .01, .5, .2)
    require(resulting_order(a, action).tolist() == [[0, 1, 3], [0, 1, 2]], "Budget and fallback smoke")
    expected["long_view_risk"].fill(.3)
    require((decide(a, expected, .01, .5, .2) == -1).all(), "Risk fallback smoke")


def train(oof, out, *, seed=42, reference=None, cache_dir=CACHE, source_dir=SOURCE, protocol_path=None,
          settings=None):
    from datetime import date, timedelta

    start = perf_counter()
    smoke()
    reference = reference or ROOT / f"runs/rankers/deepfm_{seed}"
    cache_path = cache_dir / "data_manifest.json"
    cache = read(cache_path)
    fixed_path = source_dir / "split_manifest.json"
    protocol_path = protocol_path or ROOT / "configs/protocol.json"
    fixed = read(fixed_path)
    protocol = read(protocol_path)
    require(cache["split_sha256"] == file_sha256(fixed_path) and
            cache["protocol_sha256"] == file_sha256(protocol_path), "Protocol binding changed")
    require(protocol["prediction_budget_per_request"] == CAP, "Budget changed")
    oof_file = oof / "manifest.json"
    a = read(oof_file)
    base = read(reference / "report.json")
    require(base["model"] == "deepfm" and base["seed"] == a.get("seed", 42) == seed and
            a["cache_sha256"] == base["training"]["cache_sha256"] == file_sha256(cache_path) and
            base["checkpoint_sha256"] == file_sha256(reference / "ranker.pt"), "Checkpoint/cache/seed binding failed")
    folds = {}
    for f in a["folds"]:
        fit, cal, first, last = (date.fromisoformat(f[k]) for k in ("fit_through", "calibration_day", "first", "last"))
        require(fit + timedelta(days=2) <= cal and cal + timedelta(days=2) <= first <= last, "OOF feedback leak")
        for i in range((last - first).days + 1):
            day = (first + timedelta(days=i)).isoformat()
            require(day not in folds and day <= protocol["selection_label_cutoffs_inclusive"]["fit_parameters"], "OOF fold overlap")
            folds[day] = f
    require(set(folds) == set(a["predictions"]), "OOF dates differ")
    x, yc, yr = [], [], []
    requests = 0
    for day, record in a["predictions"].items():
        for b in batches(day, record, oof, cache, fixed, cache_dir=cache_dir, source_dir=source_dir):
            use = b.actions.feasible
            x.append(b.actions.features[use])
            yc.append(b.d_category[use])
            yr.append(b.d_relevance[use])
            requests += len(b.requests)
        print("features", day, sum(map(len, x)), flush=True)
    features, label_c, label_r = map(np.concatenate, (x, yc, yr))
    require(np.isfinite(features).all() and np.array_equal(np.unique(label_c), [-1,0,1])
            and np.array_equal(np.unique(label_r), [-1,0,1]), "Invalid training matrix")
    tree = (settings or {}).get("heads", dict(max_iter=100, max_leaf_nodes=15, min_samples_leaf=100, l2_regularization=2))
    model = fit_heads(features, label_c, label_r, params=tree, seed=seed)
    print("two heads trained", len(features), flush=True)
    out.mkdir(parents=True, exist_ok=False)
    artifact = out / "heads.joblib"
    joblib.dump(model, artifact)
    restored = joblib.load(artifact)
    for name in model:
        require(np.array_equal(restored[name].predict_proba(features[:100]), model[name].predict_proba(features[:100])), "Reload")
    val = {day: list(batches(day, base["predictions"][day], reference, cache, fixed,
                             cache_dir=cache_dir, source_dir=source_dir)) for day in (*SELECT, *CHECK)}
    for chunks in val.values():
        for b in chunks:
            b.prediction = estimate(b.actions, restored)
    select = [b for day in SELECT for b in val[day]]
    check = [b for day in CHECK for b in val[day]]
    prm, grid = selector(select, protocol["noninferiority_margin_long_views"], protocol["noninferiority_margin_ndcg"],
                         (settings or {}).get("policy_grid"))
    write(out / "policy.json", dict(status="DEVELOPMENT_POLICY", seed=seed, parameters=prm,
                                     source_checkpoint=base["checkpoint_sha256"],
                                     score_source_report_sha256=file_sha256(reference / "report.json"),
                                     model_sha256=file_sha256(artifact), feature_names=FEATURE_NAMES, cap=CAP))
    learned = (lambda b: decide(b.actions, b.prediction, **prm)) if prm else (lambda b: np.full(len(b.users), -1))
    branches = {"original": lambda b: np.full(len(b.users), -1), "simple_novelty": lambda b: simple_novelty(b.actions),
                "learned_policy": learned}
    checks2 = {name: {key: evaluate(segments, arm, True) for key, segments in
                     (("selection", select), ("later_validation", check))} for name, arm in branches.items()}
    examples = {}
    for b in check:
        chosen = learned(b)
        for key, mask in (("swap", chosen >= 0), ("no_feasible", (chosen < 0) & ~b.actions.feasible.any(1)),
                          ("abstain", (chosen < 0) & b.actions.feasible.any(1))):
            if key not in examples and mask.any():
                row = np.flatnonzero(mask)[0]
                examples[key] = explain(b, row, chosen[row])
                examples[key]["day"] = b.day
    report = {"seed": seed, "train_requests": requests, "train_feasible_actions": len(features),
              "train_category_outcomes_minus_one_zero_plus_one": np.bincount(label_c + 1).tolist(),
              "train_relevance_outcomes_minus_one_zero_plus_one": np.bincount(label_r + 1).tolist(),
              "train_score_manifest_sha256": file_sha256(oof_file), "selection_days": SELECT,
              "later_validation_days": CHECK, "parameters": prm, "validation": checks2,
              "seconds": perf_counter() - start, "code_sha256": file_sha256(Path(__file__)),
              "policy_code_sha256": file_sha256(ROOT / "recflow/rerank/swap.py")}
    write(out / "grid.json", grid)
    write(out / "examples.json", examples)
    write(out / "report.json", report)
    print(f"Seed {seed}: {requests} requests, {len(features)} feasible actions on OOF scores", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--oof", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--reference", type=Path)
    p.add_argument("--cache", type=Path, default=CACHE)
    p.add_argument("--source", type=Path, default=SOURCE)
    p.add_argument("--protocol", type=Path)
    p.add_argument("--settings", type=Path)
    arg = p.parse_args()
    with threadpool_limits(limits=4):
        train(arg.oof, arg.out, seed=arg.seed, reference=arg.reference, cache_dir=arg.cache, source_dir=arg.source,
              protocol_path=arg.protocol, settings=read(arg.settings) if arg.settings else None)
