"""比较同训练预算 BCE 和 DDT 的真实硬 Top-3 指标。"""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from recflow.artifacts import file_sha256
from recflow.evaluation.metrics import measure
from recflow.experiments.train_policy import BASELINE, CACHE, SOURCE, SELECT, CHECK, aggregate, read, require, write
from recflow.data.partitions import load_day


def ild(order, category, author):
    row = np.arange(len(order))[:, None]
    c, a = category[row, order], author[row, order]
    i, j = np.triu_indices(3, k=1)
    def sim(x):
        return np.where((x[:, i] > 0) & (x[:, j] > 0), x[:, i] == x[:, j], .5)
    return 1 - .5 * (sim(c) + sim(a)).mean(1)


def run(path, plan, *, reference=BASELINE, cache_dir=CACHE, source_dir=SOURCE, output=None):
    manifest = read(path / "manifest.json")
    base = read(reference / "report.json")
    require(manifest["initial_checkpoint_sha256"] == base["checkpoint_sha256"] and
            manifest["schedule_sha256"] == file_sha256(plan) and
            manifest["cache_sha256"] == file_sha256(cache_dir / "data_manifest.json") and
            manifest.get("seed", 42) == base["seed"], "DDT inputs changed")
    require(len(manifest["arms"]["continued_bce"]["bce"]) == len(manifest["arms"]["ddt"]["bce"]) == manifest["steps"],
            "Unequal update budgets")
    fixed = read(source_dir / "split_manifest.json")
    cache = read(cache_dir / "data_manifest.json")
    sources = {"original": (base["predictions"], reference)}
    for arm, rec in manifest["arms"].items():
        require(file_sha256(path / arm / "ranker.pt") == rec["checkpoint_sha256"], "Checkpoint changed")
        sources[arm] = (rec["predictions"], path / arm)
    results, raw_loss, div = defaultdict(list), defaultdict(list), defaultdict(list)
    for day in (*SELECT, *CHECK):
        tables = load_day(source_dir, fixed, day, ("candidates", "feedback"))
        c, y = tables["candidates"], tables["feedback"]["long_view"].to_numpy()
        req = c["request_id"].to_numpy()
        start = np.r_[0, np.flatnonzero(req[1:] != req[:-1]) + 1]
        width = np.diff(np.r_[start, len(req)])
        cold = c["user_id"].to_numpy()
        cat, auth = (c[k].to_numpy() for k in ("category_level_one", "author_id"))
        z = {}
        for key, (records, location) in sources.items():
            item = records[day]
            file = location / item["file"]
            require(file_sha256(file) == item["sha256"] and item["cache_day_sha256"] == cache["paths"][day]["sha256"],
                    "Prediction/cache binding")
            with np.load(file, allow_pickle=False) as p:
                require(np.array_equal(p["candidate_index"], np.arange(len(y))), "Misaligned DDT scores")
                z[key] = p["logit"]
                raw_loss[key].append((float(np.logaddexp(0., (1 - 2 * y) * z[key]).sum(dtype=np.float64)), len(y)))
        for n in (4, 5, 6):
            starts = start[width == n]
            ix = starts[:, None] + np.arange(n)
            for key in z:
                o = np.argsort(-z[key][ix], axis=1, kind="stable")[:, :3]
                stats = measure(o, y[ix], cat[ix], auth[ix])
                values = np.column_stack([stats[k] for k in ("long_view_categories", "long_views", "ndcg3")])
                results[key].append((cold[starts], values))
                div[key].append(ild(o, cat[ix], auth[ix]))
    summary = {}
    for arm in results:
        deltas = [(u, values - base) for (u, values), (_, base) in zip(results[arm], results["continued_bce"])]
        summary[arm] = {"value": aggregate(results[arm])[0], "versus_continued_bce": aggregate(deltas)[0],
                        "hard_ild": float(np.concatenate(div[arm]).mean()),
                        "raw_logloss": sum(a for a, _ in raw_loss[arm]) / sum(n for _, n in raw_loss[arm])}
    gradients = manifest["arms"]["ddt"]["gradient_l2"]
    write(output or path / "evaluation.json", {"ddt_manifest_sha256": file_sha256(path / "manifest.json"), "results": summary,
                                     "finite_gradients": bool(np.isfinite(gradients).all()),
                                     "nonzero_gradients": int(np.count_nonzero(gradients))})
    print({k: (v["hard_ild"], v["raw_logloss"],
               v["value"]["ndcg3"]["equal_user"], v["value"]["long_view_categories"]["equal_user"]) for k, v in summary.items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ddt", type=Path, required=True)
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--reference", type=Path, default=BASELINE)
    p.add_argument("--cache", type=Path, default=CACHE)
    p.add_argument("--source", type=Path, default=SOURCE)
    args = p.parse_args()
    run(args.ddt, args.plan, reference=args.reference, cache_dir=args.cache, source_dir=args.source)
