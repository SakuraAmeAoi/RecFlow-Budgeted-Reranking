"""复算换片会用到的候选范围和原榜第 3/4 名的概率校准。"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import expit

from recflow.artifacts import file_sha256
from recflow.features.encoding import require
from recflow.evaluation.compare_rankers import MODELS, SEEDS


def metrics(y, p):
    bins = np.minimum((p * 10).astype(np.int32), 9)
    size = np.bincount(bins, minlength=10)
    bin_bias = np.bincount(bins, weights=p - y, minlength=10)
    safe = np.clip(p, 1e-15, 1 - 1e-15)
    return {
        "rows": len(y), "observed_rate": float(y.mean()), "mean_predicted": float(p.mean()),
        "ece10": float(np.abs(bin_bias).sum() / len(y)),
        "brier": float(((p - y) ** 2).mean()),
        "logloss": float(-(y * np.log(safe) + (1 - y) * np.log1p(-safe)).mean()),
        "bins": size.tolist(),
    }


def check(run, base):
    results = {key: [] for key in ("primary_pool", "baseline_positions_3_and_4")}
    report = json.loads((run / "report.json").read_text(encoding="utf-8"))
    for day, ref in report["predictions"].items():
        x, y, request, length = base[day]
        path = run / ref["file"]
        require(file_sha256(path) == ref["sha256"], "Prediction hash mismatch")
        with np.load(path, allow_pickle=False) as preds:
            require(np.array_equal(preds["candidate_index"], x), "Candidate indices differ")
            z, p = preds["logit"].astype(np.float64), preds["probability"]
        require(np.allclose(p, expit(report["calibration"]["slope"] * z + report["calibration"]["intercept"]),
                            rtol=1e-12, atol=1e-14), "Calibration parameters changed")
        starts = np.r_[0, np.flatnonzero(request[1:] != request[:-1]) + 1]
        pool = (length >= 4) & (length <= 6)
        results["primary_pool"].append((y[pool], z[pool], p[pool]))
        for n in (4, 5, 6):
            rows = starts[length[starts] == n][:, None] + np.arange(n)
            # Stable rank breaks ties by the frozen video ID order.
            edge = np.take_along_axis(rows, np.argsort(-z[rows], axis=1, kind="stable")[:, 2:4], axis=1).ravel()
            results["baseline_positions_3_and_4"].append((y[edge], z[edge], p[edge]))
    output = {}
    for group, values in results.items():
        y, z, p = (np.concatenate(v) for v in zip(*values))
        output[group] = {"uncalibrated": metrics(y, expit(z)), "calibrated": metrics(y, p)}
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads((args.cache / "data_manifest.json").read_text(encoding="utf-8"))
    base = {}
    for day, r in manifest["paths"].items():
        if r["role"] == "validation":
            path = args.cache / r["file"]
            require(file_sha256(path) == r["sha256"], "Cache hash mismatch")
            with np.load(path, allow_pickle=False) as f:
                base[day] = tuple(f[key] for key in ("candidate_index", "labels", "request", "length"))
    results = {f"{model}_{seed}": check(args.runs / f"{model}_{seed}", base) for model in MODELS for seed in SEEDS}
    with (args.runs / "calibration_by_scope.json").open("x", encoding="utf-8") as result:
        json.dump(results, result, indent=2, allow_nan=False)
    for model in MODELS:
        rows = [results[f"{model}_{seed}"] for seed in SEEDS]
        print(model, {scope: tuple(round(float(np.mean([r[scope][mode]["ece10"] for r in rows])), 6)
                    for mode in ("uncalibrated", "calibrated")) for scope in rows[0]}, flush=True)


if __name__ == "__main__":
    main()
