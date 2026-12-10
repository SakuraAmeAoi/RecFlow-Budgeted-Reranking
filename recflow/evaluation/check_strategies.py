"""用落盘的真实视频榜单独立校验 6B 的预算和逐用户统计。"""

import argparse
from pathlib import Path

import numpy as np

from recflow.artifacts import file_sha256
from recflow.data.partitions import ROOT, load_day, require
from recflow.experiments.train_policy import read, write


def selected_metrics(category, labels, total_positive):
    """Top-3 是固定长度。独立用三个单项和与重复修正复算。"""
    observed = np.where(labels > 0, category, 0)
    a, b, c = observed.T
    net = (a > 0).astype(int) + ((b > 0) & (b != a)) + ((c > 0) & (c != a) & (c != b))
    discounted = labels[:, 0] + labels[:, 1] / np.log2(3) + .5 * labels[:, 2]
    ideal = (total_positive >= 1).astype(float) + (total_positive >= 2) / np.log2(3) + .5 * (total_positive >= 3)
    ndcg = np.divide(discounted, ideal, out=np.full(len(ideal), np.nan), where=ideal > 0)
    return np.column_stack((net, labels.sum(1), ndcg))


def weighted(s):
    return s[:, 0] + s[:, 1] / np.log2(3) + .5 * s[:, 2]


def check(folder, settings):
    cfg = read(settings)
    s = read(folder / "summary.json")
    selection = folder / "validation_selection.json"
    source = ROOT / cfg["source"]
    manifest = read(source / "split_manifest.json")
    require(s["status"] == "PASS" and s["diagnostic_day"] == "2024-02-10" and s["seeds"] == cfg["seeds"]
            and s["selection_sha256"] == file_sha256(selection), "Summary/hash mismatch")
    selected = read(selection)
    require(selected["dates"] == ["2024-02-08", "2024-02-09"], "Selection boundary")
    require(selected["runner_sha256"] == file_sha256(ROOT / "recflow/experiments/validate_strategies.py") and
            selected["methods_sha256"] == file_sha256(ROOT / "recflow/rerank/baselines.py"), "Rerank source changed")
    for method, record in selected["selected"].items():
        expected = 1 if method in ("original", "continued_bce", "ddt") else 45
        require(len(record["trials"]) == expected, f"Unexpected tune budget: {method}")
    data = load_day(source, manifest, "2024-02-10", ("candidates", "feedback"))
    c, labels = data["candidates"], data["feedback"]["long_view"].to_numpy()
    r, ids, actor, category = (c[x].to_numpy() for x in ("request_id", "video_id", "user_id", "category_level_one"))
    starts = np.r_[0, np.flatnonzero(r[1:] != r[:-1]) + 1]
    ids_request = r[starts]
    user_order = None
    ref_req = None
    counts = {}
    for seed in cfg["seeds"]:
        base = ROOT / cfg["rankers"] / f"deepfm_{seed}"
        report = read(base / "report.json")
        entry = report["predictions"]["2024-02-10"]
        require(file_sha256(base / entry["file"]) == entry["sha256"], "Original validation scores changed")
        with np.load(base / entry["file"], allow_pickle=False) as pred, np.load(folder / f"seed_{seed}/diagnostic.npz",
                                                                                allow_pickle=False) as artifact:
            p, z = pred["probability"], pred["logit"]
            req = artifact["request"]
            if ref_req is None:
                ref_req = req
                user_order = artifact["users"]
            else:
                require(np.array_equal(req, ref_req) and np.array_equal(user_order, artifact["users"]),
                        "Request/user mismatch across seed")
            at = np.searchsorted(ids_request, req)
            first = starts[at]
            require(np.array_equal(r[first], req) and len(req) == s["requests_per_seed"], "Request is absent")
            width = c["candidate_count"].to_numpy()[first]
            columns = first[:, None] + np.arange(6)
            valid = np.arange(6) < width[:, None]
            columns = np.where(valid, columns, first[:, None])
            scores = np.where(valid, z[columns], -np.inf)
            raw = np.argsort(-scores, axis=1, kind="stable")[:, :3]
            original_ix = np.take_along_axis(columns, raw, axis=1)
            all_present = (labels[columns] * valid).sum(1)
            before = selected_metrics(category[original_ix], labels[original_ix], all_present)
            u, number = np.unique(actor[first], return_inverse=True)
            require(np.array_equal(u, user_order), "User mapping differs")
            checked = 0
            for tag in artifact.files:
                if not tag.startswith("ranked_"):
                    continue
                clean = tag.removeprefix("ranked_")
                names = artifact[tag]
                match = (ids[columns][:, :, None] == names[:, None, :]) & valid[:, :, None]
                require((match.sum(axis=1) == 1).all(), f"Ranked item outside frozen candidates: {clean}")
                member = np.take_along_axis(columns, match.argmax(axis=1), axis=1)
                changed = (member != original_ix).sum(1)
                require((changed <= 1).all() and np.array_equal(member[:, 0], original_ix[:, 0]),
                        f"Changed protected positions: {clean}")
                base_value = weighted(p[original_ix])
                gap = np.divide(np.maximum(0, base_value - weighted(p[member])), base_value,
                                out=np.zeros(len(base_value)), where=base_value > 0)
                require((gap <= .015 + 1e-12).all(), f"Budget failed: {clean}")
                key = clean.replace("__", "/")
                expected = s["per_seed"][str(seed)][key]
                require(np.isclose(gap.mean(), expected["request_means"]["prediction_loss"], atol=1e-12)
                        and int((changed > 0).sum()) == expected["swaps_or_order_changes"], f"Wrong costs: {clean}")
                delta = selected_metrics(category[member], labels[member], all_present) - before
                by_user = []
                for metric in delta.T:
                    use = np.isfinite(metric)
                    n = np.bincount(number[use], minlength=len(u))
                    sums = np.bincount(number[use], weights=metric[use], minlength=len(u))
                    by_user.append(np.divide(sums, n, out=np.zeros_like(sums), where=n > 0))
                require(np.allclose(np.column_stack(by_user), artifact[clean], atol=1e-11), f"Per-user gains differ: {clean}")
                checked += 1
            counts[str(seed)] = checked
    write(folder / "independent_check.json", {"status": "PASS", "seed_ranked_arms": counts,
                                              "requests_per_seed": s["requests_per_seed"],
                                              "validation_selection_sha256": file_sha256(selection)})
    print("PASS", counts, "ranked arms reproduced from saved video IDs")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--settings", type=Path, default=ROOT / "configs/training.json")
    args = p.parse_args()
    check(args.run, args.settings)
