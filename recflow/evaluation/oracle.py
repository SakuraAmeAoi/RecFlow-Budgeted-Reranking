"""用验证标签穷举 RecFlow 单次换片。仅可用于事后衡量改进空间。"""

import argparse
from collections import defaultdict
import json
from math import fsum, isclose
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import expit

from recflow.artifacts import file_sha256
from recflow.evaluation.metrics import WEIGHTS, measure
from recflow.data.partitions import ROOT, load_day, require

SEEDS = (42, 43, 44)
BUDGETS = (.0, .005, .01, .015, .02, .03)
SOURCE = ROOT / "runs/partitions"
RANKER = ROOT / "runs/rankers"
CACHE = ROOT / "runs/features"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def oracle(prob, raw, label, category, author, cap, epsilon):
    """每次只替换第2或3位，保留其他位置。原榜永远可选。"""
    count, width = prob.shape
    rows = np.arange(count)
    base_order = raw[:, :3]
    base = measure(base_order, label, category, author)
    base_c, base_y, base_n = [base[key] for key in ("long_view_categories", "long_views", "ndcg3")]
    base_score = (prob[rows[:, None], base_order] * WEIGHTS).sum(1)
    best_c = np.zeros(count, np.int8)
    best_y = np.zeros(count, np.int8)
    best_n = np.zeros(count)
    loss_best = np.zeros(count)
    old = np.full(count, -1, np.int8)
    new = old.copy()
    position = old.copy()
    feasible_count = np.zeros(count, np.int8)
    simultaneous = np.zeros(count, bool)
    quality_possible = np.zeros(count, bool)
    same_count_gain = np.zeros(count, bool)
    sweep = np.zeros((count, len(BUDGETS)), np.int8)
    best_free = np.zeros(count, np.int8)
    for slot in (1, 2):
        out = raw[:, slot]
        for extra in range(3, width):
            replacement = raw[:, extra]
            order = base_order.copy()
            order[:, slot] = replacement
            result = measure(order, label, category, author)
            c = result["long_view_categories"] - base_c
            y = result["long_views"] - base_y
            n = np.nan_to_num(result["ndcg3"] - base_n)
            cost = np.maximum((prob[rows, out] - prob[rows, replacement]) * WEIGHTS[slot], 0)
            loss = np.divide(cost, base_score, out=np.zeros(count), where=base_score > 0)
            valid = loss <= cap + epsilon
            safe = (y >= 0) & (n >= -epsilon)
            feasible_count += valid
            candidates = valid & safe
            simultaneous |= candidates & (c > 0) & (n > epsilon)
            quality_possible |= candidates & (n > epsilon)
            same_count_gain |= candidates & (y == 0) & (c > 0)
            require((safe | (c <= 0)).all(), "A single-slot diversity gain must insert a long view")
            np.maximum(best_free, np.where(valid, c, 0), out=best_free, casting="unsafe")
            for i, b in enumerate(BUDGETS):
                np.maximum(sweep[:, i], np.where((loss <= b + epsilon) & safe, c, 0),
                           out=sweep[:, i], casting="unsafe")
            # 先最大化类别增加。平局时偏好长看条数、NDCG、较小预测损失。
            tied_c = c == best_c
            tied_y = y == best_y
            better = ((c > best_c) | (tied_c & (y > best_y)) |
                      (tied_c & tied_y & (n > best_n + epsilon)) |
                      (tied_c & tied_y & (np.abs(n - best_n) <= epsilon) & (loss < loss_best - epsilon)))
            take = candidates & (c > 0) & better
            for a, b in ((best_c, c), (best_y, y), (best_n, n), (loss_best, loss),
                         (old, out), (new, replacement)):
                a[take] = b[take]
            position[take] = slot
    require(np.array_equal(best_c, best_free), "Budget-only and no-loss bounds must agree here")
    require((best_c <= 1).all() and (best_y >= 0).all(), "Unexpected single-swap gain")
    return dict(base_c=base_c, base_y=base_y, base_n=base_n, gain=best_c, delta_y=best_y,
                delta_n=best_n, loss=loss_best, old=old, new=new, position=position,
                feasible_count=feasible_count, both=simultaneous, quality=quality_possible,
                same_count_gain=same_count_gain, sweep=sweep)


def direct(prob, order, y, c, limit=.015, tolerance=1e-12):
    """独立参考，逐条用标量求和和集合计数。"""
    w = (1., 1 / np.log2(3), .5)
    start = tuple(order[:3])
    baseline = fsum(prob[i] * v for i, v in zip(start, w))
    def values(a):
        return len({c[i] for i in a if c[i] > 0 and y[i] == 1}), sum(y[i] for i in a), fsum(y[i] * v for i, v in zip(a, w))
    before = values(start)
    feasible = 0
    gains = []
    both = quality = same_count_gain = False
    for slot in (1, 2):
        for j in order[3:]:
            a = list(start)
            a[slot] = j
            score = fsum(prob[i] * v for i, v in zip(a, w))
            if baseline and (baseline - score) / baseline > limit + tolerance:
                continue
            feasible += 1
            after = values(a)
            if after[1] >= before[1] and after[2] >= before[2] - tolerance:
                gains.append(after[0] - before[0])
                quality |= after[2] > before[2] + tolerance
                both |= after[0] > before[0] and after[2] > before[2] + tolerance
                same_count_gain |= after[0] > before[0] and after[1] == before[1]
    return max([0, *gains]), feasible, both, quality, same_count_gain


def check_cases():
    p = np.array([[.8, .7, .6, .59], [.8, .7, .6, .10], [.8, .7, .6, .59]])
    rank = np.tile(np.arange(4), (3, 1))
    y = np.array([[1, 1, 0, 1], [1, 1, 0, 1], [1, 1, 1, 1]])
    c = np.array([[1, 1, 2, 3]] * 3)
    result = oracle(p, rank, y, c, c, .015, 1e-12)
    require(result["gain"].tolist() == [1, 0, 0] and result["both"].tolist() == [True, False, False]
            and not result["same_count_gain"].any(),
            "Hand-calculated switch fixture")
    rng = np.random.default_rng(123)
    for n in (4, 5, 6):
        probs = rng.integers(0, 101, (512, n)) / 100
        labels = rng.integers(0, 2, (512, n))
        cats = rng.integers(0, 5, (512, n))
        orders = np.argsort(-probs, axis=1, kind="stable")
        result = oracle(probs, orders, labels, cats, cats, .015, 1e-12)
        actual = zip(*(result[k] for k in ("gain", "feasible_count", "both", "quality", "same_count_gain")))
        expected = [direct(*row) for row in zip(probs, orders, labels, cats)]
        require(list(actual) == expected, "Random exhaustiveness fixture")


def scores_for(day, candidate_index, seed, cache, info):
    run = RANKER / f"deepfm_{seed}"
    record = info["predictions"][day]
    path = run / record["file"]
    require(record["cache_day_sha256"] == cache["paths"][day]["sha256"] and
            file_sha256(path) == record["sha256"], "Unexpected score export")
    with np.load(path, allow_pickle=False) as arr:
        index, logit, probability = (arr[key] for key in ("candidate_index", "logit", "probability"))
    require(np.array_equal(index, candidate_index) and np.isfinite(logit).all()
            and ((probability >= 0) & (probability <= 1)).all(), "Score/label alignment")
    slope, intercept = (info["calibration"][k] for k in ("slope", "intercept"))
    require(slope > 0 and np.allclose(probability, expit(logit.astype(np.float64) * slope + intercept),
                                     atol=1e-12, rtol=0), "Frozen calibration differs")
    return logit, probability


def profile(table, target_users):
    """按请求时已知的日历史统计条数与长看类别广度。"""
    hist = table["user_id"].to_numpy()
    if not len(hist):
        return np.zeros(len(target_users), np.int8), np.zeros(len(target_users), np.int8)
    keys, inv, counts = np.unique(hist, return_inverse=True, return_counts=True)
    c = table["category_level_one"].to_numpy()
    known = (c > 0) & (table["long_view"].to_numpy() == 1)
    pairs = np.unique(np.column_stack((inv[known], c[known])), axis=0)
    breadth = np.bincount(pairs[:, 0], minlength=len(keys))
    pos = np.searchsorted(keys, target_users)
    match = (pos < len(keys)) & (keys[np.minimum(pos, len(keys) - 1)] == target_users)
    count, diversity = np.zeros(len(target_users), np.int8), np.zeros(len(target_users), np.int8)
    count[match], diversity[match] = counts[pos[match]], breadth[pos[match]]
    return count, diversity


def joined(parts):
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def average_user(user, value):
    users, inverse = np.unique(user, return_inverse=True)
    return users, np.bincount(inverse, weights=value) / np.bincount(inverse)


def stats(a):
    gains, both, quality, possible = (a[k] for k in ("gain", "both", "quality", "feasible_count"))
    positive = np.isfinite(a["base_n"])
    user, equal = average_user(a["user"], gains)
    _, user_both = average_user(a["user"], both)
    _, user_same_count = average_user(a["user"], a["same_count_gain"])
    return {
        "requests": len(gains), "users": len(user), "positive_requests": int(positive.sum()),
        "requests_with_feasible_swap": int((possible > 0).sum()),
        "capacity_no_feasible_swap": int((possible == 0).sum()),
        "feasible_but_neither_coverage_nor_ndcg_improves": int(((possible > 0) & (gains == 0) & ~quality).sum()),
        "quality_only_opportunity": int(((gains == 0) & quality).sum()),
        "coverage_opportunity_without_strict_joint": int(((gains > 0) & ~both).sum()),
        "strict_joint_opportunity": int(both.sum()),
        "coverage_gain_with_identical_long_view_count_requests": int(a["same_count_gain"].sum()),
        "equal_user_category_gain_at_identical_long_view_count": float(user_same_count.mean()),
        "coverage_gain_fraction_of_positive": float(gains.sum() / positive.sum()) if positive.any() else None,
        "strict_joint_fraction_of_positive": float(both.sum() / positive.sum()) if positive.any() else None,
        "unchanged_by_category_oracle": int((gains == 0).sum()),
        "coverage_improvement_requests": int(gains.sum()),
        "users_with_opportunity": int((equal > 0).sum()),
        "request_mean_category_before": float(a["base_c"].mean()),
        "request_mean_category_after": float((a["base_c"] + gains).mean()),
        "request_mean_category_gain": float(gains.mean()),
        "equal_user_category_gain": float(equal.mean()),
        "equal_user_joint_fraction": float(user_both.mean()),
        "mean_changed_predicted_loss": float(a["loss"][gains > 0].mean()) if gains.any() else None,
        "max_predicted_loss": float(a["loss"].max()),
        "position_2_changes": int((a["position"] == 1).sum()),
        "position_3_changes": int((a["position"] == 2).sum()),
        "request_mean_ndcg_before": float(a["base_n"][positive].mean()) if positive.any() else None,
        "request_mean_ndcg_after": float((a["base_n"][positive] + a["delta_n"][positive]).mean()) if positive.any() else None,
        "request_mean_long_view_gain": float(a["delta_y"].mean()),
        "no_positive_requests": int((~positive).sum()),
        "positive_but_no_known_label_category": int((positive & ~a["known_positive"]).sum()),
        "requests_unbudgeted_gain": int(a["uncapped"].sum()),
        "budget_curve": {str(b): int(a["sweep"][:, i].sum()) for i, b in enumerate(BUDGETS)},
    }


def cohort(a):
    # 用户画像以验证期第一次进入主口径的请求为准，后续请求沿用分桶。
    order = np.lexsort((a["request"], a["stamp"], a["user"]))
    _, starts, inverse = np.unique(a["user"][order], return_index=True, return_inverse=True)
    anchors = order[starts]
    h, b = a["history"][anchors], a["breadth"][anchors]
    scopes = {"history_0": h == 0, "history_1_to_19": (h > 0) & (h < 20), "history_20": h == 20,
              "known_long_view_categories_0_to_2": b <= 2, "known_long_view_categories_3_to_5": (b >= 3) & (b <= 5),
              "known_long_view_categories_6_plus": b >= 6}
    output = {}
    for key, u_mask in scopes.items():
        mask = order[u_mask[inverse]]
        if len(mask):
            output[key] = stats({k: v[mask] for k, v in a.items()})
    return output


def run(out):
    check_cases()
    start = perf_counter()
    protocol_path = ROOT / "configs/protocol.json"
    protocol = read_json(protocol_path)
    cap, eps = protocol["prediction_budget_per_request"], protocol["budget_tolerance"]
    require(cap == .015 and protocol["k"] == 3, "Scenario uses the frozen Top-3 budget")
    manifest_path = SOURCE / "split_manifest.json"
    manifest = read_json(manifest_path)
    cache_file = CACHE / "data_manifest.json"
    cache = read_json(cache_file)
    require(cache["split_sha256"] == file_sha256(manifest_path) and
            cache["protocol_sha256"] == file_sha256(protocol_path), "Frozen protocol changed")
    days = [d for d, item in manifest["days"].items() if item["partition"] == "validation" and
            d <= protocol["selection_label_cutoffs_inclusive"]["select_policy"]]
    out.mkdir(parents=True, exist_ok=False)
    models, records = {}, defaultdict(list)
    for seed in SEEDS:
        run_dir = RANKER / f"deepfm_{seed}"
        report_file = run_dir / "report.json"
        info = read_json(report_file)
        require(info["model"] == "deepfm" and info["seed"] == seed and
                info["training"]["cache_sha256"] == file_sha256(cache_file) and
                list(info["predictions"]) == days and file_sha256(run_dir / "ranker.pt") == info["checkpoint_sha256"],
                "Frozen ranker changed")
        models[seed] = info
    summary = {"seeds": SEEDS, "days": days, "budget": cap, "scope": "4–6 distinct exposed videos",
               "actions": "keep top-1 or whole list; a swap replaces exactly rank 2 or 3 with one candidate from below rank 3",
               "selection": "highest positive long-view category gain, then more long views, higher NDCG, lower predicted loss",
               "data_hashes": {"split": file_sha256(manifest_path), "cache": file_sha256(cache_file),
                               "protocol": file_sha256(protocol_path), "oracle": file_sha256(Path(__file__)),
                               "metrics": file_sha256(ROOT / "recflow/evaluation/metrics.py"),
                               "ranker_reports": {seed: file_sha256(RANKER / f"deepfm_{seed}/report.json") for seed in SEEDS}},
               "per_seed": {}, "per_day": {}, "artifacts": {}, "brute_force_fixtures": 1539}
    rng = np.random.default_rng(44)
    checked = 0
    for day in days:
        tables = load_day(SOURCE, manifest, day)
        c, f = tables["candidates"], tables["feedback"]
        user, req, stamp, vid, cat, author, index = [c[k].to_numpy() for k in
            ("user_id", "request_id", "request_timestamp", "video_id", "category_level_one", "author_id", "candidate_index")]
        labels = f["long_view"].to_numpy()
        starts = np.r_[0, np.flatnonzero(req[1:] != req[:-1]) + 1]
        lengths = np.diff(np.r_[starts, len(req)])
        require(int(((lengths >= 4) & (lengths <= 6)).sum()) == manifest["days"][day]["primary_requests"], "Candidate scope changed")
        history, breadth = profile(tables["history"], user[starts])
        for seed in SEEDS:
            logits, probability = scores_for(day, index, seed, cache, models[seed])
            pieces = []
            for n in (4, 5, 6):
                which = np.flatnonzero(lengths == n)
                anchor = starts[which]
                ix = anchor[:, None] + np.arange(n)
                p, y, tags = probability[ix], labels[ix], cat[ix]
                raw = np.argsort(-logits[ix], axis=1, kind="stable")
                a = oracle(p, raw, y, tags, author[ix], cap, eps)
                for j in rng.choice(len(anchor), size=100, replace=False):
                    observed = tuple(a[key][j] for key in ("gain", "feasible_count", "both", "quality", "same_count_gain"))
                    require(observed == direct(p[j], raw[j], y[j], tags[j], cap, eps), "Independent real request failed")
                    checked += 1
                # Same single-slot action space with the probability constraint removed.
                score_free = oracle(p, raw, y, tags, author[ix], 1., eps)["gain"]
                ii = np.arange(len(ix))
                a.update(user=user[anchor], request=req[anchor], stamp=stamp[anchor],
                         length=lengths[which], uncapped=score_free, history=history[which], breadth=breadth[which],
                         old_video=np.where(a["old"] >= 0, vid[ix[ii, a["old"]]], -1),
                         new_video=np.where(a["new"] >= 0, vid[ix[ii, a["new"]]], -1),
                         known_positive=((y == 1) & (tags > 0)).any(1))
                pieces.append(a)
            a = joined(pieces)
            path = out / f"oracle_{day}_seed{seed}.npz"
            np.savez_compressed(path, **a)
            summary["artifacts"][f"{day}_{seed}"] = {"file": path.name, "sha256": file_sha256(path)}
            summary["per_day"].setdefault(day, {})[seed] = stats(a)
            records[seed].append(a)
            print(day, seed, len(a["gain"]), int(a["gain"].sum()), int(a["both"].sum()), flush=True)
    for seed, values in records.items():
        a = joined(values)
        result = stats(a)
        _, baseline = average_user(a["user"][np.isfinite(a["base_n"])], a["base_n"][np.isfinite(a["base_n"])])
        require(isclose(baseline.mean(), models[seed]["validation"]["ndcg"]["all_positive_primary"]["equal_user_mean"],
                        abs_tol=1e-12), "Baseline NDCG differs from step 3")
        require(sum(result[k] for k in ("capacity_no_feasible_swap", "feasible_but_neither_coverage_nor_ndcg_improves",
                                         "quality_only_opportunity", "coverage_opportunity_without_strict_joint",
                                         "strict_joint_opportunity")) == result["requests"], "Non-exhaustive opportunity buckets")
        result["user_cohorts"] = cohort(a)
        summary["per_seed"][seed] = result
    summary["independent_real_requests_checked"] = checked
    summary["elapsed_seconds"] = perf_counter() - start
    with (out / "summary.json").open("x", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, allow_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/oracle")
    run(parser.parse_args().out)
