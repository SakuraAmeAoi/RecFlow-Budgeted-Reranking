"""在一次时间留出评估中回放锁定的 RecFlow 策略与对照。"""

import argparse
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
from scipy.special import expit

from recflow.rerank.baselines import Block, COLUMNS, FIXED, choose, materialize, outcome, use_model
from recflow.experiments.freeze import ARMS, authorized, read, ref, verify_lock, write
from recflow.evaluation.metrics import measure, prediction_loss
from recflow.features.encoding import ROOT, require
from recflow.rerank.swap import enumerate_actions, outcomes
from recflow.experiments.train_policy import Batch

DELTA = (*COLUMNS, "category_coverage_gain", "same_author_pair_gain", "known_author_pair_gain")
ABSOLUTE = ("long_view_categories", "long_views", "ndcg3", "category_coverage", "same_author_pairs", "known_author_pairs")


def load_arrays(record):
    with np.load(authorized(record), allow_pickle=False) as file:
        return dict(file)


def add(dst, user, data, n):
    for col in range(data.shape[1]):
        dst[:, col] += np.bincount(user, np.nan_to_num(data[:, col]), minlength=n)


def handle(method, choice, block, cap, before):
    order = materialize(block, method, choice)
    b = block.batch
    delta = outcome(block, method, choice)
    after = measure(order, b.labels, b.category, b.author)
    loss = prediction_loss(order, b.actions.base, b.probability)
    if method not in FIXED:
        require(np.array_equal(order[:, 0], b.actions.base[:, 0]), "Protected position changed")
        require(not np.any(loss > cap + 1e-12), "Hard budget violation in gated strategy")
    require(np.allclose(delta[:, 4], loss, atol=1e-12), "Prediction loss mismatch")
    require(np.allclose(delta[:, :3], np.column_stack([after[k] - before[k] for k in ABSOLUTE[:3]]),
                        equal_nan=True, atol=1e-12), "Outcome metric mismatch")
    result = np.column_stack((delta, *[after[k] - before[k] for k in ABSOLUTE[3:]]))
    result[:, 5] = loss > cap + 1e-12
    return result


def evaluate_seed(seed, files, predictions, lock, keys, settings):
    n = len(keys)
    counts = np.zeros((2, n, 2), np.int64)
    base = np.zeros((2, n, len(ABSOLUTE)))
    arms = np.zeros((len(ARMS), n, len(DELTA)))
    max_loss = np.zeros(len(ARMS))
    scopes = {}
    days = {}
    hist_summary = np.zeros((4, len(ARMS), len(DELTA)))
    hist_count = np.zeros((4, 2), dtype=np.int64)
    weights = lock["models"][str(seed)]
    policy = joblib.load(authorized(weights["policy"]["weights"]))
    cap = lock["decision"]["prediction_cap"]
    for day, entry in files["days"].items():
        x = load_arrays(entry["feature"])
        y = load_arrays(entry["label"])
        z = load_arrays(predictions["days"][day]["logits"])
        require(np.array_equal(x["candidate_index"], y["candidate_index"]) and
                np.array_equal(x["candidate_index"], z["candidate_index"]), "Evaluation input order changed")
        p = expit(z[f"{seed}_original"].astype(np.float64) * weights["original"]["calibration"][0] +
                  weights["original"]["calibration"][1])
        request = x["request_id"]
        starts = np.flatnonzero(np.r_[True, request[1:] != request[:-1]])
        lengths = np.diff(np.r_[starts, len(request)])
        require(len(starts) == entry["requests"] and np.array_equal(lengths, x["candidate_count"][starts]),
                "Groups no longer match candidate manifest")
        days[day] = dict(requests=len(starts), eligible=entry["eligible_requests"], exposures=len(request))
        for width in np.unique(lengths):
            selected = starts[lengths == width]
            scopes[int(width)] = scopes.get(int(width), 0) + len(selected)
            # 固定最大组尺寸以控制工作集，所有模型共享完全相同的行索引。
            for first in range(0, len(selected), 16000):
                start = selected[first:first + 16000]
                i = start[:, None] + np.arange(width)
                uid = np.searchsorted(keys, x["user_id"][start])
                req = request[start]
                label = y["label"][i]
                positive = label.any(axis=1)
                category, author, probs = x["category_level_one"][i], x["author_id"][i], p[i]
                logits = z[f"{seed}_original"][i]
                order = np.argsort(-logits, axis=1, kind="stable")[:, :3]
                observed = measure(order, label, category, author)
                absolute = np.column_stack([observed[k] for k in ABSOLUTE])
                ledger = np.column_stack((np.ones(len(i), dtype=np.int8), positive))
                add(base[1], uid, absolute, n)
                for j in range(2):
                    counts[1, :, j] += np.bincount(uid, ledger[:, j], minlength=n).astype(np.int64)
                if not 4 <= width <= 6:
                    continue
                add(base[0], uid, absolute, n)
                for j in range(2):
                    counts[0, :, j] += np.bincount(uid, ledger[:, j], minlength=n).astype(np.int64)
                hist = x["history_count"][start]
                cohorts = np.digitize(hist, (1, 5, 20))
                for j in range(2):
                    hist_count[:, j] += np.bincount(cohorts, ledger[:, j], minlength=4).astype(np.int64)
                action = enumerate_actions(logits, probs, category, author, x["dense"][i], x["ids"][i],
                                           x["history"][x["lookup"][start]], cap)
                c, w, ndcg, nb = outcomes(action, label, category)
                batch = Batch(day, action, x["user_id"][start], req, label, category, author, probs, c, w, ndcg, nb, {})
                factor = settings["personalization_cap_minimum_factor"]
                personal = factor + (1 - factor) * np.minimum(1, x["history_breadth"][start] /
                                                              settings["personalization_maximum_breadth"])
                personal[hist < settings["personalization_minimum_history"]] = 1
                fixed = {"original": order}
                for method in ("continued_bce", "ddt"):
                    fixed[method] = np.argsort(-z[f"{seed}_{method}"][i], axis=1, kind="stable")[:, :3]
                estimates = use_model(action, policy)
                block = Block(batch, personal, fixed, {"learned_fixed": estimates, "learned_dynamic": estimates})
                for arm, name in enumerate(ARMS):
                    method = name.split("/")[0]
                    choice = choose(block, method, lock["arms"][name])
                    result = handle(method, choice, block, cap, observed)
                    add(arms[arm], uid, result, n)
                    max_loss[arm] = max(max_loss[arm], result[:, 4].max())
                    add(hist_summary[:, arm], cohorts, result, 4)
        print(f"seed {seed} {day} requests={len(starts)} eligible={entry['eligible_requests']}", flush=True)
    return counts, base, arms, max_loss, scopes, days, hist_summary, hist_count


def normalized(values, c):
    den = np.repeat(c[:, :1], values.shape[-1], axis=1)
    den[:, 2] = c[:, 1]
    return np.divide(values, den, out=np.full_like(values, np.nan), where=den > 0)


def summarize(counts, base, arms, max_loss):
    scopes = {}
    for i, scope in enumerate(("eligible", "all_requests")):
        c = counts[i]
        t = c.sum(axis=0)
        baseline = normalized(base[i], c)
        before = {k: float(x) for k, x in zip(ABSOLUTE, np.nanmean(baseline, axis=0))}
        summary = {}
        for idx, name in enumerate(ARMS):
            v = arms[idx]
            agg = v.sum(axis=0)
            macro = np.nanmean(normalized(v, c), axis=0)
            request = agg / t[0]
            request[2] = agg[2] / t[1]
            wp = base[i].sum(axis=0)[4:6] + agg[-2:]
            summary[name] = {"user_macro_delta": dict(zip(DELTA, map(float, macro))),
                             "request_mean_delta": dict(zip(DELTA, map(float, request))),
                             "absolute_user_macro": {key: before[key] + float(macro[j]) for j, key in enumerate(ABSOLUTE[:4])
                                                     if j < 3} | {"category_coverage": before["category_coverage"] + float(macro[9])},
                             "mean_predicted_loss": float(request[4]), "max_predicted_loss": float(max_loss[idx]),
                             "same_author_repetition_rate": float(wp[0] / wp[1]),
                             "budget_violations": int(agg[5]), "changed_requests": int(agg[3]),
                             "harmed_requests": int(agg[6]), "helped_requests": int(agg[7])}
        scopes[scope] = {"users": int((c[:, 0] > 0).sum()), "ndcg_users": int((c[:, 1] > 0).sum()),
                         "requests": int(t[0]), "ndcg_requests": int(t[1]), "original_user_macro": before, "arms": summary}
    return scopes


def interval(values, draws, rng):
    """重抽用户这一实体，在该用户内保留所有请求和三个种子的配对。"""
    present = np.isfinite(values)
    data = np.nan_to_num(values)
    points = []
    for begin in range(0, draws, 24):
        nr = min(draws - begin, 24)
        idx = rng.integers(len(values), size=(nr, len(values)), dtype=np.int32)
        points.append(data[idx].sum(axis=1) / present[idx].sum(axis=1))
    limits = np.quantile(np.concatenate(points), (.025, .975), axis=0)
    return {"mean": np.nanmean(values, axis=0).tolist(), "lo": limits[0].tolist(), "hi": limits[1].tolist()}


def evaluate(lock_file, cache_file, score_file, out):
    start = perf_counter()
    lock = verify_lock(lock_file)
    cache, scores = read(cache_file), read(score_file)
    require(scores["freeze"] == cache["freeze"] == ref(lock_file) and scores["cache"] == ref(cache_file),
            "Input was scored under a different lock")
    require(list(cache["days"]) == list(scores["days"]) == lock["test_days"], "Missing held-out day")
    settings = read(ROOT / "configs/validation.json")
    keys = []
    for day in cache["days"].values():
        with np.load(authorized(day["feature"]), allow_pickle=False) as f:
            keys.append(np.unique(f["user_id"]))
    keys = np.unique(np.concatenate(keys))
    out.mkdir(parents=True, exist_ok=False)
    seeds = {}
    by_user = []
    results = {}
    for seed in lock["seeds"]:
        counts, base, arms, max_loss, support, days, hist, hist_n = evaluate_seed(seed, cache, scores, lock, keys, settings)
        results[str(seed)] = summarize(counts, base, arms, max_loss)
        seeds[str(seed)] = arms
        if by_user:
            require(np.array_equal(by_user[0], counts), "Different user support across seeds")
        by_user.append(counts)
        write(out / f"seed_{seed}.json", {"scopes": results[str(seed)], "history_group_counts": hist_n.tolist(),
                                          "history_group_delta_sums": dict(zip(ARMS, hist.transpose(1, 0, 2).tolist()))})
    np.savez_compressed(out / "user_outcomes.npz", user=keys, counts=counts, **{f"seed_{s}": a for s, a in seeds.items()})
    average = np.mean(list(seeds.values()), axis=0)
    draws, rng = lock["decision"]["bootstrap_draws"], np.random.default_rng(lock["decision"]["bootstrap_seed"])
    contrasts = {}
    for first, second in (lock["primary_comparison"], *lock["secondary_comparisons"]):
        delta = average[ARMS.index(first), :, :3] - average[ARMS.index(second), :, :3]
        pair = f"{first} vs {second}"
        contrasts[pair] = {}
        for i, scope in enumerate(("eligible", "all_requests")):
            included = counts[i, :, 0] > 0
            contrasts[pair][scope] = interval(normalized(delta[included], counts[i][included]), draws, rng)
    first, second = lock["primary_comparison"]
    ci = contrasts[f"{first} vs {second}"]["eligible"]
    d = lock["decision"]
    violations = sum(v["eligible"]["arms"][first]["budget_violations"] for v in results.values())
    gates = {"diversity_superiority": ci["lo"][0] > 0, "noninferior_long_view": ci["lo"][1] > -d["long_view_margin"],
             "noninferior_ndcg": ci["lo"][2] > -d["ndcg_margin"], "zero_budget_violations": violations == 0,
             "practical_category_target": ci["mean"][0] >= d["category_practical_target"]}
    matched = [np.mean([[r["eligible"]["arms"][arm]["request_mean_delta"][metric] for r in results.values()]
                         for metric in ("changed", "prediction_loss")], axis=1) for arm in ("learned_fixed/matched", "novelty/matched")]
    diff = np.abs(matched[0] - matched[1])
    matched_result = {"swap_rate_diff": float(diff[0]), "mean_prediction_loss_diff": float(diff[1]),
                      "within_mutual_tolerance": bool(diff[0] <= settings["matched_tolerance_swap_rate"] and
                                                      diff[1] <= settings["matched_tolerance_mean_loss"])}
    write(out / "summary.json", {"status": "COMPLETED", "freeze": ref(lock_file), "scores": ref(score_file), "cache": ref(cache_file),
                                "metrics": DELTA, "history_groups": ["0", "1–4", "5–19", "20"], "scopes": list(results["42"]),
                                "candidate_lengths": support, "days": days, "seeds": results, "matched": matched_result,
                                "paired_contrasts": contrasts, "primary_gates": gates,
                                "primary_accepted": all(v for k, v in gates.items() if k != "practical_category_target"),
                                "seconds": perf_counter() - start})
    print(gates, matched_result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("freeze", "cache", "scores", "out"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    evaluate(args.freeze.resolve(), args.cache.resolve(), args.scores.resolve(), args.out.resolve())
