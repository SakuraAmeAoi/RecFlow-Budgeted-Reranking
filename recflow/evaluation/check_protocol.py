"""用训练日估计用户样本量，并独立复核冻结历史与排序指标。"""

from collections import Counter, defaultdict
from datetime import date, timedelta
from math import ceil
from pathlib import Path
from statistics import NormalDist
import argparse
import json

import numpy as np

from recflow.data.audit import start_mask
from recflow.evaluation.metrics import measure, prediction_loss
from recflow.data.partitions import HISTORY, ROOT, load_day, midnight, require
from recflow.artifacts import file_sha256


def fixtures():
    y = np.array([[1, 1, 0, 1], [0, 0, 0, 0], [1, 1, 0, 0]])
    c = np.array([[2, 2, 3, 4], [2, 0, 1, 3], [0, 4, 1, 2]])
    author = np.array([[3, 3, 4, 7], [0, 1, 2, 3], [2, 2, 4, 2]])
    original = np.tile([0, 1, 2], (3, 1))
    order = np.tile([0, 1, 3], (3, 1))
    base, new = [measure(x, y, c, author) for x in (original, order)]
    require(base["long_view_categories"].tolist() == [1, 0, 1] and new["long_view_categories"].tolist() == [2, 0, 1],
            "Category count and unknown handling")
    require(np.isclose(base["ndcg3"][0], (1 + 1 / np.log2(3)) / (1.5 + 1 / np.log2(3)))
            and new["ndcg3"][0] == 1 and np.isnan(new["ndcg3"][1]), "NDCG fixture")
    require(new["same_author_pairs"].tolist() == [1, 0, 3]
            and new["known_author_pairs"].tolist() == [3, 1, 3], "Author pair fixture")
    p = np.tile([.9, .7, .5, .49], (3, 1))
    expected = .005 / (.9 + .7 / np.log2(3) + .25)
    require(np.allclose(prediction_loss(order, original, p), expected), "Prediction budget fixture")
    for invalid in (np.tile([0, 0, 1], (3, 1)), np.tile([0, 1, 4], (3, 1))):
        try:
            measure(invalid, y, c, author)
        except ValueError:
            continue
        raise ValueError("Invalid order accepted")


def independently_check_history(root, manifest):
    """重新拼冻结曝光。按普通 Python 排序，为跨各阶段抽到的用户重找最近 20 条。"""
    rng = np.random.default_rng(20261209)
    check_days = ["2024-01-13", "2024-01-14", "2024-01-15", "2024-02-05", "2024-02-08", "2024-02-11"]
    current = {}
    for day in check_days:
        data = load_day(root, manifest, day, ("candidates", "history"))
        users = np.unique(data["candidates"]["user_id"].to_numpy())
        sampled = set(map(int, rng.choice(users, 60, replace=False)))
        observed = defaultdict(list)
        history = data["history"]
        select = np.isin(history["user_id"].to_numpy(), list(sampled))
        for row in history.filter(select).to_pylist():
            observed[row["user_id"]].append(tuple(row[name] for name in
                ("request_timestamp", "request_id", "video_id", "category_level_one", "long_view")))
        current[day] = (sampled, observed)
    all_users = set().union(*(users for users, _ in current.values()))
    indexed = defaultdict(list)
    for day in manifest["days"]:
        if date.fromisoformat(day) >= date.fromisoformat(check_days[-1]) - timedelta(days=1):
            break
        data = load_day(root, manifest, day, ("candidates", "feedback"))
        c, y = data["candidates"], data["feedback"]
        rows = np.flatnonzero(np.isin(c["user_id"].to_numpy(), list(all_users)))
        take = [c[key].to_numpy()[rows] for key in
                ("user_id", "request_timestamp", "request_id", "video_id", "category_level_one")]
        for user, t, request, video, category, label in zip(*take, y["long_view"].to_numpy()[rows]):
            indexed[int(user)].append((int(t), int(request), int(video), int(category), int(label)))
    checked_rows = 0
    for day, (users, observed) in current.items():
        cutoff = midnight(date.fromisoformat(day) - timedelta(days=1))
        for user in users:
            expected = sorted(e for e in indexed[user] if e[0] < cutoff)[-HISTORY:]
            require(observed[user] == expected, f"History replay mismatch: {day}")
            checked_rows += len(expected)
    return {"dates": check_days, "user_day_pairs": sum(len(v[0]) for v in current.values()),
            "rows_rebuilt": checked_rows, "status": "PASS"}


def fit_categories(root, manifest, periods):
    total, relevant = Counter(), Counter()
    for day, entry in manifest["days"].items():
        if not periods[0] <= day <= periods[1]:
            continue
        require(entry["partition"] == "train", "Pilot fitting must use training data")
        data = load_day(root, manifest, day, ("candidates", "feedback"))
        tags = data["candidates"]["category_level_one"].to_numpy()
        y = data["feedback"]["long_view"].to_numpy()
        total.update(dict(zip(*np.unique(tags, return_counts=True))))
        relevant.update(dict(zip(*np.unique(tags[y == 1], return_counts=True))))
    mean = sum(relevant.values()) / sum(total.values())
    scores = {tag: (relevant[tag] + 50 * mean) / (count + 50) for tag, count in total.items() if tag > 0}
    return scores, mean


def pilot_day(c, labels, rates, fallback, config):
    """模拟轻量换片以估计同一用户内配对差的波动。选片步骤不看标签。"""
    date_indices = c["candidate_index"].to_numpy()
    groups = np.flatnonzero(start_mask([c["request_id"].to_numpy()]))
    sizes = np.diff(np.r_[groups, len(date_indices)])
    tags = c["category_level_one"].to_numpy()
    values, rev = np.unique(tags, return_inverse=True)
    score = np.array([rates.get(t, fallback) for t in values])[rev]
    users = c["user_id"].to_numpy()
    reports = defaultdict(list)
    all_users = []
    changed = []
    for n in (4, 5, 6):
        starts = groups[sizes == n]
        ix = starts[:, None] + np.arange(n)
        # Raw columns already ordered by video ID. Stable sorting preserves that tie rule.
        p, cats, auteurs, y = (a[ix] for a in (score, tags, c["author_id"].to_numpy(), labels))
        rank = np.argsort(-p, axis=1, kind="stable")
        raw = rank[:, :3]
        alt = raw.copy()
        for j in range(3, n):
            inside = np.take_along_axis(cats, raw, axis=1)
            replacement = rank[:, j]
            category = cats[np.arange(len(ix)), replacement]
            fresh = (category > 0) & (category[:, None] != inside).all(axis=1)
            try_order = raw.copy()
            try_order[:, 2] = replacement
            within = prediction_loss(try_order, raw, p) <= config["prediction_budget_per_request"]
            accepts = fresh & within & (alt[:, 2] == raw[:, 2])
            alt[accepts, 2] = replacement[accepts]
        old, new = (measure(order, y, cats, auteurs) for order in (raw, alt))
        for name in ("long_view_categories", "long_views", "ndcg3"):
            reports[name].append(new[name] - old[name])
        all_users.append(users[starts])
        changed.append(alt[:, 2] != raw[:, 2])
    return np.concatenate(all_users), {name: np.concatenate(v) for name, v in reports.items()}, np.concatenate(changed)


def power(root, manifest, config):
    rates, fallback = fit_categories(root, manifest, config["score_fit_period_for_power"])
    daily = {}
    for day, info in manifest["days"].items():
        if not config["power_days"][0] <= day <= config["power_days"][1]:
            continue
        require(info["partition"] == "train", "Power must use training days only")
        tables = load_day(root, manifest, day, ("candidates", "feedback"))
        users, metrics, changed = pilot_day(tables["candidates"], tables["feedback"]["long_view"].to_numpy(),
                                          rates, fallback, config)
        record = {"requests": len(users), "changed_requests": int(changed.sum()), "metrics": {}}
        for name, delta in metrics.items():
            good = np.isfinite(delta)
            _, index = np.unique(users[good], return_inverse=True)
            values = np.bincount(index, weights=delta[good]) / np.bincount(index)
            record["metrics"][name] = {"users": len(values), "paired_user_sd": float(values.std(ddof=1)),
                                       "pilot_mean_difference": float(values.mean())}
        daily[day] = record
    alpha, target = (config[key] for key in ("alpha_one_sided", "target_power_per_outcome"))
    z_sum = NormalDist().inv_cdf(1 - alpha) + NormalDist().inv_cdf(target)
    distance = {"long_view_categories": config["minimum_worthwhile_long_view_category_gain"],
                "long_views": config["noninferiority_margin_long_views"],
                "ndcg3": config["noninferiority_margin_ndcg"]}
    required = {}
    for key, effect in distance.items():
        max_sd = max(day["metrics"][key]["paired_user_sd"] for day in daily.values())
        planned = ceil((z_sum * max_sd / effect) ** 2)
        stress = ceil((z_sum * max_sd * config["variance_stress_sd_multiplier"] / effect) ** 2)
        required[key] = {"max_daily_sd": max_sd, "distance_from_null": effect, "users": planned,
                         "users_sd_stress": stress,
                         "min_observed_pilot_users_per_day": min(x["metrics"][key]["users"] for x in daily.values())}
    return {"pilot_arm": "fixed smoothed category-rate ranker; one budget-safe swap into a new known category at position 3",
            "assumed_true_guardrail_differences": 0, "scope": "4-6 already-exposed candidates",
            "normal_paired_planning": required, "by_day": daily}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "runs/partitions")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    manifest_file = args.root / "split_manifest.json"
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    config_file = ROOT / "configs/protocol.json"
    config = json.loads(config_file.read_text(encoding="utf-8"))
    fixtures()
    seen = set()
    for day, info in manifest["days"].items():
        require(day < manifest["schedule_inclusive"]["test"][0], "Holdout in the development manifest")
        for record in info["files"].values():
            name = record["path"]
            require(name not in seen and file_sha256(args.root / name) == record["sha256"], f"Artifact changed: {name}")
            seen.add(name)
    for purpose, (before, after) in zip(config["selection_label_cutoffs_inclusive"],
                                                (("train", "calibration"), ("calibration", "validation"), ("validation", "test"))):
        cut = date.fromisoformat(config["selection_label_cutoffs_inclusive"][purpose])
        require(cut.isoformat() in manifest["days"] and manifest["days"][cut.isoformat()]["partition"] == before
                and cut + timedelta(days=2) <= date.fromisoformat(manifest["schedule_inclusive"][after][0]),
                f"Selection labels may cross the availability cutoff: {purpose}")
    report = {"hand_calculated_metric_fixtures": "PASS",
              "verified_development_artifact_count": len(seen), "selection_label_cutoffs": "PASS",
              "split_manifest_sha256": file_sha256(manifest_file), "protocol_sha256": file_sha256(config_file),
              "check_script_sha256": file_sha256(Path(__file__)),
              "metric_script_sha256": file_sha256(ROOT / "recflow/evaluation/metrics.py"),
              "history": independently_check_history(args.root, manifest),
              "sample_size": power(args.root, manifest, config)}
    output = args.out or args.root / "protocol_checks.json"
    with output.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps({**report["history"], **report["sample_size"]["normal_paired_planning"]}, indent=2))


if __name__ == "__main__":
    main()
