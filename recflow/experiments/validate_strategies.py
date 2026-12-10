"""RecFlow 策略验证。用较早验证日选配置，在较晚验证日回放三种子。"""

import argparse
from collections import defaultdict
from dataclasses import fields
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from recflow.artifacts import file_sha256
from recflow.rerank.baselines import (Block, COLUMNS, CONTEXT_COLUMNS, FIXED, HISTORY_COLUMNS, TUNABLE,
                                       choose, grid, materialize, outcome, uniform, use_model)
from recflow.evaluation.metrics import measure, prediction_loss
from recflow.data.partitions import ROOT, load_day, require
from recflow.evaluation.oracle import profile
from recflow.experiments.train_strategies import Inputs, checked, inventory, verify_score
from recflow.rerank.swap import Actions
from recflow.experiments.train_policy import Batch, CHECK, SELECT, batches, read, write


METHODS = (*FIXED, *TUNABLE)


def mask_batch(b, size):
    if not size or len(b.users) <= size:
        return b
    cut = slice(0, size)
    a = b.actions
    acts = Actions(**{f.name: getattr(a, f.name)[cut] if f.name != "slot" else a.slot for f in fields(Actions)})
    return Batch(b.day, acts, b.users[cut], b.requests[cut], b.labels[cut], b.category[cut], b.author[cut],
                 b.probability[cut], b.d_category[cut], b.d_relevance[cut], b.d_ndcg[cut], b.ndcg_base[cut],
                 {k: v[cut] for k, v in b.all_metadata.items()})


def verify_upstream(spec, upstream, seed):
    shared = read(upstream / "inputs.json")
    require(all(shared[k] == v for k, v in spec.inputs.items()), "Training upstream inputs changed")
    origin = upstream / f"seed_{seed}"
    for stage in ("oof", "ddt", "policy", "verify"):
        marker = read(origin / stage / "completed.json")
        require(marker["binding"]["seed"] == seed and marker["binding"]["inputs_sha256"] == file_sha256(upstream / "inputs.json")
                and inventory(origin / stage) == marker["files"], f"Incomplete upstream artifact: {seed}/{stage}")
    require(read(origin / "verify/acceptance.json")["status"] == "PASS", "Seed was never accepted")
    return origin


def fit_ablations(spec, origin, seed, out):
    """保留共同精排，使用同一 OOF 动作重新拟合删特征的两个版本。"""
    cache = read(spec.cache / "data_manifest.json")
    oof = origin / "oof"
    report = read(oof / "manifest.json")
    parts, yc, yy = [], [], []
    for day, entry in report["predictions"].items():
        require(cache["paths"][day]["role"] == "train", "Ablation fit outside training")
        for b in batches(day, entry, oof, cache, spec.fixed, cache_dir=spec.cache, source_dir=spec.source):
            ok = b.actions.feasible
            parts.append(b.actions.features[ok])
            yc.append(b.d_category[ok])
            yy.append(b.d_relevance[ok])
    x, y, relevance = map(np.concatenate, (parts, yc, yy))
    require(len(x) == read(origin / "policy/report.json")["train_feasible_actions"], "Ablation action sample changed")
    out.mkdir(parents=True, exist_ok=False)
    result = {}
    for key, removed in (("no_history", HISTORY_COLUMNS), ("no_context", CONTEXT_COLUMNS)):
        masked = x.copy()
        masked[:, removed] = 0
        models = {m: HistGradientBoostingClassifier(**spec.cfg["heads"], early_stopping=False, random_state=seed).fit(masked, target)
                  for m, target in (("category", y), ("relevance", relevance))}
        path = out / f"{key}.joblib"
        joblib.dump(models, path)
        result[key] = {"file": path.name, "sha256": file_sha256(path), "removed": removed}
    result["training_actions"] = len(x)
    result["oof_manifest_sha256"] = file_sha256(oof / "manifest.json")
    write(out / "manifest.json", result)


def blocks(spec, origin, seed, dates, cfg, model_dir, limit):
    source_report = spec.base[seed]
    fixed = spec.fixed
    cache = read(spec.cache / "data_manifest.json")
    models = read(model_dir / "manifest.json")
    p = read(origin / "policy/policy.json")
    checked(origin / "policy/heads.joblib", p["model_sha256"])
    full = joblib.load(origin / "policy/heads.joblib")
    masked = {}
    for name in ("no_history", "no_context"):
        item = models[name]
        checked(model_dir / item["file"], item["sha256"])
        masked[name] = (joblib.load(model_dir / item["file"]), tuple(item["removed"]))
    ddt = read(origin / "ddt/manifest.json")
    for day in dates:
        require(cache["paths"][day]["role"] == "validation", "Experiment outside validation")
        histories = load_day(spec.source, fixed, day, ("history",))["history"]
        scores = {}
        for method in ("continued_bce", "ddt"):
            entry = ddt["arms"][method]["predictions"][day]
            gpu = origin / "ddt" / method
            verify_score(gpu, day, entry, spec.files[day], spec.aligned[day], f"{day}.npz")
            with np.load(gpu / entry["file"], allow_pickle=False) as score:
                scores[method] = score["logit"]
        for batch in batches(day, source_report["predictions"][day], spec.ref(seed), cache, fixed,
                             cache_dir=spec.cache, source_dir=spec.source):
            b = mask_batch(batch, limit)
            hist, breadth = profile(histories, b.users)
            min_factor = cfg["personalization_cap_minimum_factor"]
            personal = min_factor + (1 - min_factor) * np.minimum(
                1, breadth / cfg["personalization_maximum_breadth"])
            personal[hist < cfg["personalization_minimum_history"]] = 1
            orig = b.actions.base
            fixed_orders = {"original": orig}
            for method, z in scores.items():
                fixed_orders[method] = np.argsort(-z[b.all_metadata["source_indices"]], axis=1, kind="stable")[:, :3]
            common = use_model(b.actions, full)
            estimates = {key: common for key in ("learned_fixed", "learned_dynamic", "no_risk")}
            for key, (model, removed) in masked.items():
                estimates[key] = use_model(b.actions, model, removed)
            yield Block(b, personal, fixed_orders, estimates)


class Layout:
    """同一套请求和用户索引用于全部方法，NDCG 的分母独立。"""

    def __init__(self, chunks):
        self.chunks = chunks
        self.requests = np.concatenate([b.batch.requests for b in chunks])
        require(len(np.unique(self.requests)) == len(self.requests), "Duplicate request")
        user = np.concatenate([b.batch.users for b in chunks])
        self.user, self.index = np.unique(user, return_inverse=True)
        self.positive = np.concatenate([np.isfinite(b.batch.ndcg_base) for b in chunks])
        self.counts = np.bincount(self.index, minlength=len(self.user))
        self.pos_counts = np.bincount(self.index[self.positive], minlength=len(self.user))
        self.ndcg_users = self.pos_counts > 0

    def reduce(self, value):
        require(len(value) == len(self.requests) and np.array_equal(np.isfinite(value[:, 2]), self.positive), "Missing rows")
        per_user = []
        for j in range(3):
            count = self.pos_counts if j == 2 else self.counts
            total = np.bincount(self.index, weights=np.nan_to_num(value[:, j]), minlength=len(self.user))
            per_user.append(np.divide(total, count, out=np.zeros_like(total), where=count > 0))
        return np.column_stack(per_user), np.nanmean(value, axis=0)

    @staticmethod
    def compare(reference, other):
        require(np.array_equal(reference["request"], other.requests) and np.array_equal(reference["users"], other.user)
                and np.array_equal(reference["positive"], other.ndcg_users), "Across-seed request alignment failed")


def evaluate(layout, method, param, *, verify=False, disable=False):
    parts, choices_all = [], []
    for b in layout.chunks:
        choices = b.batch.actions.base if disable else choose(b, method, param)
        real_method = "original" if disable else method
        value = outcome(b, real_method, choices)
        if verify and real_method not in FIXED:
            order = materialize(b, real_method, choices)
            p = prediction_loss(order, b.batch.actions.base, b.batch.probability)
            require(np.allclose(p, value[:, 4], atol=1e-12) and (p <= .015 + 1e-12).all() and
                    np.array_equal(order[:, 0], b.batch.actions.base[:, 0]), "Rank slot/budget verification")
            obs = measure(order, b.batch.labels, b.batch.category, b.batch.author)
            ref = measure(b.batch.actions.base, b.batch.labels, b.batch.category, b.batch.author)
            for i, key in enumerate(("long_view_categories", "long_views", "ndcg3")):
                require(np.allclose(value[:, i], obs[key] - ref[key], equal_nan=True), "Proxy-to-ranked outcome verification")
            choices_all.append(np.take_along_axis(b.batch.all_metadata["videos"], order, axis=1))
        parts.append(value)
    value = np.concatenate(parts)
    per_user, per_request = layout.reduce(value)
    return per_user, per_request, value if verify else None, np.concatenate(choices_all) if choices_all else None


def user_means(data, user_mask):
    return [float(data[:, 0].mean()), float(data[:, 1].mean()), float(data[user_mask, 2].mean())]


def floors(data, user_mask):
    return [float(x.mean() - 1.96 * x.std(ddof=1) / np.sqrt(len(x)))
            for x in (data[:, 0], data[:, 1], data[user_mask, 2])]


def select(tune, layout, cfg, protocol, grids):
    selections = {}
    for method, (users, req) in tune.items():
        trials = []
        data, rates = users.mean(axis=0), req.mean(axis=0)
        for i, (x, rate) in enumerate(zip(data, rates)):
            avg, lower = user_means(x, layout["positive"]), floors(x, layout["positive"])
            valid = lower[1] > -protocol["noninferiority_margin_long_views"] and lower[2] > -protocol["noninferiority_margin_ndcg"]
            trials.append({"i": i, "parameters": grids[method][i], "user_gain": avg, "lower": lower,
                           "change_rate": float(rate[3]), "loss": float(rate[4]), "violation_rate": float(rate[5]),
                           "guardrails": bool(valid and rate[5] == 0),
                           "qualified": bool(valid and rate[5] == 0 and avg[0] > 0)})
        if method in FIXED:
            selections[method] = {"native": trials[0], "matched": None, "trials": trials}
            continue
        passing = [t for t in trials if t["qualified"]]
        best = max(passing, key=lambda t: (t["user_gain"][0], t["user_gain"][2], -t["loss"])) if passing else None
        def distance(t):
            return (abs(t["change_rate"] - cfg["matched_target_swap_rate"]) / cfg["matched_tolerance_swap_rate"],
                    abs(t["loss"] - cfg["matched_target_mean_loss"]) / cfg["matched_tolerance_mean_loss"])
        matched_pool = [t for t in trials if t["guardrails"] and t["change_rate"] > 0]
        in_range = [t for t in matched_pool if max(distance(t)) <= 1]
        if in_range:
            matched = max(in_range, key=lambda t: (t["user_gain"][0], -sum(distance(t))))
        else:
            matched = min(matched_pool, key=lambda t: (max(distance(t)), sum(distance(t)), -t["user_gain"][0])) if matched_pool else None
        selections[method] = {"native": best, "matched": matched, "target_supported": bool(in_range), "trials": trials}
    return selections


def paired_intervals(rows, mask, cfg, names):
    chunks = [[], [], []]
    for j in range(3):
        columns = np.column_stack([rows[name][:, j] for name in names])
        if j == 2:
            columns = columns[mask]
        rng = np.random.default_rng(cfg["paired_bootstrap_seed"])
        output = []
        n = len(columns)
        for start in range(0, cfg["paired_bootstrap_draws"], 50):
            k = min(50, cfg["paired_bootstrap_draws"] - start)
            weights = np.zeros((k, n))
            draw = rng.integers(n, size=(k, n))
            for i in range(k):
                weights[i] = np.bincount(draw[i], minlength=n)
            output.append(weights @ columns / n)
        chunks[j] = np.concatenate(output)
    return chunks


def confidence(boot, names, first, second=None):
    a = names.index(first)
    b = None if second is None else names.index(second)
    return [np.quantile(x[:, a] if b is None else x[:, a] - x[:, b], [.025, .975]).tolist() for x in boot]


def smoke():
    ids = np.array([10, 20, 30, 40], np.int64)
    assert np.array_equal(uniform(ids, 1203), uniform(ids, 1203))
    assert not np.array_equal(uniform(ids, 1203), uniform(ids, 5897))


def run(config_file, settings, upstream, out, *, small):
    started = perf_counter()
    cfg = read(config_file)
    spec = Inputs(settings)
    spec.preflight()
    require(cfg["seeds"] == spec.cfg["seeds"] and tuple(cfg["tune_days"]) == SELECT and (cfg["diagnostic_day"],) == CHECK,
            "Seed or date protocol changed")
    require(max(cfg["caps"]) <= spec.frozen["prediction_budget_per_request"], "Tune caps exceed frozen limit")
    smoke()
    out.mkdir(parents=True, exist_ok=False)
    seeds = [43] if small else cfg["seeds"]
    limit = 1024 if small else None
    grids = {key: grid(key, cfg) for key in METHODS}
    require(all(len(v) == (1 if k in FIXED else 45) for k, v in grids.items()), "Unequal tune budgets")
    tune = {}
    reference, origins = None, {}
    for seed in seeds:
        origin = origins[seed] = verify_upstream(spec, upstream, seed)
        model_dir = out / f"seed_{seed}" / "ablated_models"
        fit_ablations(spec, origin, seed, model_dir)
        layout = Layout(list(blocks(spec, origin, seed, cfg["tune_days"], cfg, model_dir, limit)))
        if reference is None:
            reference = {"request": layout.requests, "users": layout.user, "positive": layout.ndcg_users}
        else:
            Layout.compare(reference, layout)
        for method in METHODS:
            pairs = [evaluate(layout, method, param)[:2] for param in grids[method]]
            matrix, rates = map(np.asarray, zip(*pairs))
            if method not in tune:
                tune[method] = ([], [])
            tune[method][0].append(matrix)
            tune[method][1].append(rates)
        print("TUNE", seed, len(layout.requests), flush=True)
    tune = {name: tuple(map(np.asarray, values)) for name, values in tune.items()}
    choices = select(tune, reference, cfg, spec.frozen, grids)
    del tune
    traditional = [m for m in ("novelty", "mmr", "fixed_budget", "personal_budget") if choices[m]["native"]]
    reference_method = max(traditional, key=lambda m: choices[m]["native"]["user_gain"][0]) if traditional else "original"
    selection = out / "validation_selection.json"
    write(selection, {"config_sha256": file_sha256(config_file), "weights_phase_sha256": file_sha256(upstream / "inputs.json"),
                      "runner_sha256": file_sha256(Path(__file__)),
                      "methods_sha256": file_sha256(ROOT / "recflow/rerank/baselines.py"),
                      "strongest_qualified_rule": reference_method,
                      "upstream_stages": {str(seed): {stage: file_sha256(origins[seed] / stage / "completed.json")
                                                      for stage in ("oof", "ddt", "policy", "verify")} for seed in seeds},
                      "scope": "development_only", "seeds": seeds, "dates": cfg["tune_days"],
                      "selected": choices, "tune_requests_each_seed": len(reference["request"])})
    checksum = file_sha256(selection)
    arms = {f"{m}/{mode}": (m, s[mode]) for m, s in choices.items()
            for mode in ("native", "matched") if mode == "native" or m not in FIXED}
    for m in ("no_history", "no_risk", "no_context", "learned_dynamic"):
        arms[f"{m}/locked"] = (m, choices["learned_fixed"]["native"])
    arms["personal_budget/locked"] = ("personal_budget", choices["fixed_budget"]["native"])
    diagnostic, per_seed, ref = defaultdict(list), {}, None
    for seed in seeds:
        layout = Layout(list(blocks(spec, origins[seed], seed, CHECK, cfg, out / f"seed_{seed}" / "ablated_models", limit)))
        if ref is None:
            ref = {"request": layout.requests, "users": layout.user, "positive": layout.ndcg_users}
        else:
            Layout.compare(ref, layout)
        table, arrays = {}, {}
        for k, (method, picked) in arms.items():
            who, rate, details, video = evaluate(layout, method, picked["parameters"] if picked else {},
                                                 verify=True, disable=picked is None)
            diagnostic[k].append(who)
            table[k] = {"equal_user": user_means(who, layout.ndcg_users),
                        "request_means": dict(zip(COLUMNS, map(float, rate))),
                        "swaps_or_order_changes": int(details[:, 3].sum()),
                        "budget_violations": int(details[:, 5].sum()),
                        "trained_scenario": method in ("continued_bce", "ddt")}
            arrays[k.replace("/", "__")] = who
            if video is not None:
                arrays["ranked_" + k.replace("/", "__")] = video
        np.savez_compressed(out / f"seed_{seed}/diagnostic.npz", request=layout.requests, users=layout.user,
                            positive_user=layout.ndcg_users, **arrays)
        per_seed[seed] = table
        print("DIAGNOSTIC", seed, len(layout.requests), flush=True)
    names = list(arms)
    merged = {key: np.mean(values, axis=0) for key, values in diagnostic.items()}
    boot = paired_intervals(merged, ref["positive"], cfg, names)
    summary = {name: {"equal_user": user_means(merged[name], ref["positive"]),
                      "paired_95pct_vs_original": confidence(boot, names, name),
                      "request_means": {key: float(np.mean([per_seed[seed][name]["request_means"][key] for seed in seeds]))
                                        for key in COLUMNS}} for name in names}
    pair_specs = [(f"{m}/matched", "learned_fixed/matched") for m in
                  ("novelty", "mmr", "fixed_budget", "personal_budget", "random", "no_history", "no_context", "no_risk", "learned_dynamic")]
    pair_specs += [(f"{m}/locked", "learned_fixed/native") for m in ("no_history", "no_risk", "no_context", "learned_dynamic")]
    pair_specs += [("personal_budget/locked", "fixed_budget/native"), ("ddt/native", "continued_bce/native")]
    pair_specs += [("learned_fixed/native", f"{reference_method}/native")]
    differences = {}
    for first, second in pair_specs:
        fr, sr = (summary[k]["request_means"] for k in (first, second))
        rate_gap, loss_gap = fr["changed"] - sr["changed"], fr["prediction_loss"] - sr["prediction_loss"]
        differences[first + " vs " + second] = {"difference": user_means(merged[first] - merged[second], ref["positive"]),
                                                "paired95": confidence(boot, names, first, second),
                                                "change_rate_gap": rate_gap, "mean_loss_gap": loss_gap,
                                                "within_later_tolerances": abs(rate_gap) <= cfg["matched_tolerance_swap_rate"] and
                                                abs(loss_gap) <= cfg["matched_tolerance_mean_loss"]}
    require(checksum == file_sha256(selection), "Selection was altered during diagnostics")
    write(out / "summary.json", {"status": "SMOKE" if small else "PASS", "seeds": seeds,
                                 "selection_sha256": checksum, "diagnostic_day": CHECK[0],
                                 "strongest_qualified_rule": reference_method,
                                 "metric_order": COLUMNS[:3], "requests_per_seed": len(ref["request"]),
                                 "users": len(ref["users"]), "ndcg_users": int(ref["positive"].sum()),
                                 "holdout_files_opened": 0, "per_seed": per_seed, "summary": summary,
                                 "paired_comparisons": differences, "elapsed_seconds": perf_counter() - started})
    print("PASS" if not small else "SMOKE PASS", out, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=ROOT / "configs/validation.json")
    p.add_argument("--settings", type=Path, default=ROOT / "configs/training.json")
    p.add_argument("--upstream", type=Path, default=ROOT / "runs/strategy_training")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    with threadpool_limits(limits=4):
        run(args.config, args.settings, args.upstream, args.out, small=args.smoke)
