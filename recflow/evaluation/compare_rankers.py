"""核验证据并汇总三种子 RecFlow 精排对照。"""

import argparse
import json
from pathlib import Path

import numpy as np

from recflow.artifacts import file_sha256
from recflow.features.encoding import require


MODELS = ("logistic", "mlp", "deepfm", "din", "interest", "interest_equal", "din_no_history")
SEEDS = (42, 43, 44)


def fingerprint(report, run):
    require(file_sha256(run / "ranker.pt") == report["checkpoint_sha256"], "Checkpoint hash mismatch")
    for row in report["predictions"].values():
        require(file_sha256(run / row["file"]) == row["sha256"], "Predictions hash mismatch")


def compare(scores, first, second, metric):
    vectors = []
    for seed in SEEDS:
        a, b = scores[first, seed], scores[second, seed]
        id_key = "ndcg_user" if metric == "ndcg" else "gauc_user"
        require(np.array_equal(a[id_key], b[id_key]), "Mismatched eligible users")
        vectors.append(a[metric] - b[metric])
    x = np.mean(vectors, axis=0)
    rng = np.random.default_rng(42)
    samples = np.concatenate([x[rng.integers(len(x), size=(50, len(x)))].mean(axis=1) for _ in range(100)])
    return {"metric": metric, "model": first, "reference": second, "n_users": len(x),
            "mean_difference": float(x.mean()), "paired_bootstrap_95": np.quantile(samples, [.025, .975]).tolist(),
            "per_seed": {str(s): float(v.mean()) for s, v in zip(SEEDS, vectors)}}


def metrics(report):
    v = report["validation"]
    return {"auc": v["auc"], "gauc": v["gauc"], "raw_logloss": v["raw"]["logloss"],
            "cal_logloss": v["calibrated"]["logloss"], "raw_ece10": v["raw"]["ece10"],
            "cal_ece10": v["calibrated"]["ece10"], "raw_brier": v["raw"]["brier"],
            "cal_brier": v["calibrated"]["brier"],
            "ndcg3": v["ndcg"]["all_positive_primary"]["equal_user_mean"],
            "ndcg3_request_mean": v["ndcg"]["all_positive_primary"]["request_mean"],
            "max_allocated_vram_mib": report["cuda_peak_allocated_mib"],
            "epoch_train_seconds_mean": float(np.mean([e["train_seconds"] for e in report["epochs"]])),
            "epoch_rows_per_second_mean": float(np.mean([e["training_rows_per_second"] for e in report["epochs"]]))}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    args = p.parse_args()
    reports, scores = {}, {}
    for model in MODELS:
        for seed in SEEDS:
            run = args.directory / f"{model}_{seed}"
            report = json.loads((run / "report.json").read_text(encoding="utf-8"))
            require(report["model"] == model and report["seed"] == seed and report["reload_matches"], "Wrong run")
            fingerprint(report, run)
            reports[model, seed] = report
            with np.load(run / "user_scores.npz", allow_pickle=False) as f:
                scores[model, seed] = dict(f)
    signature = set()
    for report in reports.values():
        t = report["training"]
        v = report["validation"]
        signature.add((t["cache_sha256"], t["code_runner_sha256"], t["code_model_sha256"], t["batch_size"],
                       tuple(e["training_rows"] for e in report["epochs"]),
                       tuple((d, a["cache_day_sha256"]) for d, a in report["predictions"].items()),
                       v["rows"], v["gauc_users"], v["ndcg"]["all_positive_primary"]["requests"]))
    require(len(signature) == 1, "Different frozen inputs, code, or training budgets")
    table = {}
    for model in MODELS:
        rows = {str(seed): metrics(reports[model, seed]) for seed in SEEDS}
        tab = list(rows.values())
        table[model] = {"per_seed": rows,
                        "mean": {key: float(np.mean([s[key] for s in tab])) for key in tab[0]},
                        "sd": {key: float(np.std([s[key] for s in tab], ddof=1)) for key in tab[0]},
                        "selected_epochs": [reports[model, seed]["selected_epoch"] for seed in SEEDS]}
    pairs = [(m, "logistic") for m in MODELS[1:5]]
    pairs.extend([("deepfm", "mlp"), ("interest", "din"), ("interest", "deepfm"),
                  ("interest", "interest_equal"), ("din", "din_no_history")])
    paired = [compare(scores, a, b, metric) for a, b in pairs for metric in ("auc", "ndcg")]
    result = {"seeds": SEEDS, "models": table, "paired": paired, "bootstrap_draws": 5000,
              "validation_counts": {key: reports["logistic", 42]["validation"][key] for key in ("rows", "users", "gauc_users")},
              "validation_ndcg_counts": reports["logistic", 42]["validation"]["ndcg"]["all_positive_primary"],
              "prespecified_checkpoint_selection": "lowest uncalibrated validation LogLoss, then earliest epoch",
              "lowest_mean_uncalibrated_logloss": min(MODELS[:5], key=lambda m: table[m]["mean"]["raw_logloss"]),
              "best_equal_user_ndcg": max(MODELS[:5], key=lambda m: table[m]["mean"]["ndcg3"])}
    with (args.directory / "summary.json").open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    for model, row in table.items():
        print(model, " ".join(f"{v:.6f}" for v in row["mean"].values()))


if __name__ == "__main__":
    main()
