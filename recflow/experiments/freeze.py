"""锁定从验证期产生的 RecFlow 配置和权重，供最终评估各阶段校验。"""

import argparse
from datetime import date, timedelta
import json
from pathlib import Path

from recflow.artifacts import file_sha256
from recflow.features.encoding import ROOT, require

RUN6A = ROOT / "runs/strategy_training"
RUN6B = ROOT / "runs/strategy_validation"
SOURCE = ROOT / "runs/partitions"
CACHE = ROOT / "runs/features"
CONFIG = ROOT / "configs/protocol.json"
DEV_AUDIT = ROOT / "runs/exposure_audit/data_audit.json"
ARCHIVE = ROOT / "data/recflow/realshow.tar.gz"
RAW_DEV = ROOT / "data/recflow/development_realshow"
FIRST, LAST = date(2024, 2, 12), date(2024, 2, 18)
TEST_DAYS = tuple((FIRST + timedelta(days=i)).isoformat() for i in range((LAST - FIRST).days + 1))
ARMS = (
    "original/native", "novelty/native", "mmr/native", "fixed_budget/native", "personal_budget/native",
    "continued_bce/native", "ddt/native", "learned_fixed/native", "learned_dynamic/native",
    "novelty/matched", "mmr/matched", "personal_budget/matched", "learned_fixed/matched",
)
CODE = ("recflow/experiments/freeze.py", "recflow/data/holdout.py", "recflow/experiments/score_holdout.py", "recflow/evaluation/holdout.py",
        "recflow/features/encoding.py", "recflow/models/rankers.py", "recflow/data/partitions.py", "recflow/evaluation/metrics.py",
        "recflow/rerank/baselines.py", "recflow/rerank/swap.py", "recflow/evaluation/oracle.py", "recflow/experiments/train_ranker.py")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    with path.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, indent=2, allow_nan=False, ensure_ascii=False)
        f.write("\n")


def ref(path):
    return {"file": path.relative_to(ROOT).as_posix(), "sha256": file_sha256(path)}


def authorized(fingerprint):
    path = ROOT / fingerprint["file"]
    require(path.is_file() and file_sha256(path) == fingerprint["sha256"], f"Checksum differs: {path.name}")
    return path


def verify_lock(path):
    d = read(path)
    require(d["state"] == "FROZEN_BEFORE_TEST" and d["seeds"] == [42, 43, 44] and tuple(d["test_days"]) == TEST_DAYS
            and tuple(d["arms"]) == ARMS, "Wrong final freeze")
    for entry in d["bindings"].values():
        authorized(entry)
    for seed in d["models"].values():
        for m in seed.values():
            authorized(m["weights"])
    return d


def freeze(path):
    validation = RUN6B / "validation_selection.json"
    checks = read(RUN6B / "independent_check.json")
    config, selected = read(CONFIG), read(validation)
    require(checks["status"] == "PASS" and checks["validation_selection_sha256"] == file_sha256(validation)
            and selected["seeds"] == [42, 43, 44] and selected["dates"] == ["2024-02-08", "2024-02-09"],
            "Development selection not verified")
    source = read(SOURCE / "split_manifest.json")
    input_hash = read(RUN6A / "inputs.json")
    require(source["schedule_inclusive"]["test"] == [TEST_DAYS[0], TEST_DAYS[-1]] and not any(d in source["days"] for d in TEST_DAYS),
            "Wrong original holdout")
    require(file_sha256(SOURCE / "split_manifest.json") == input_hash["split_sha256"] and
            file_sha256(CACHE / "data_manifest.json") == input_hash["cache_sha256"], "Data source changed")
    require(file_sha256(ROOT / "recflow/rerank/baselines.py") == selected["methods_sha256"], "Methods changed")
    best = selected["strongest_qualified_rule"] + "/native"
    require(best in ARMS, "Unknown comparator")
    locked = {"state": "FROZEN_BEFORE_TEST", "seeds": [42, 43, 44], "test_days": TEST_DAYS,
              "primary_comparison": ["learned_fixed/native", best],
              "secondary_comparisons": [["learned_fixed/matched", "novelty/matched"],
                                         ["learned_fixed/native", "original/native"], ["ddt/native", "continued_bce/native"]],
              "history": "Latest 20 logged events available through D-2; train rate statistics stop on 2024-02-03",
              "scopes": {"primary": "4–6 candidates in a single logged request",
                         "full": "unsupported request lengths fall back to the same original Top-min(3,n) in all arms"},
              "decision": {"min_category_gain_ci": 0., "category_practical_target": config["minimum_worthwhile_long_view_category_gain"],
                           "long_view_margin": config["noninferiority_margin_long_views"],
                           "ndcg_margin": config["noninferiority_margin_ndcg"],
                           "prediction_cap": config["prediction_budget_per_request"],
                           "bootstrap_draws": 5000, "bootstrap_seed": 20261210},
              "arms": {}, "models": {}, "bindings": {}}
    for name in ARMS:
        m, kind = name.split("/")
        chosen = selected["selected"][m][kind]
        require(chosen is not None, f"No validation selection for {name}")
        locked["arms"][name] = chosen["parameters"]
    for seed in locked["seeds"]:
        base = ROOT / f"runs/rankers/deepfm_{seed}"
        entry = read(base / "report.json")
        require(entry["seed"] == seed and entry["checkpoint_sha256"] == file_sha256(base / "ranker.pt"), "Wrong DeepFM")
        run = RUN6A / f"seed_{seed}"
        policy = read(run / "policy/policy.json")
        require(policy["seed"] == seed and policy["source_checkpoint"] == entry["checkpoint_sha256"] and
                policy["model_sha256"] == file_sha256(run / "policy/heads.joblib"), "Policy weights changed")
        ddt = read(run / "ddt/manifest.json")
        require(ddt["initial_checkpoint_sha256"] == entry["checkpoint_sha256"] and
                ddt["arms"]["ddt"]["batch_sha256"] == ddt["arms"]["continued_bce"]["batch_sha256"], "Training pairing changed")
        by_arm = {"original": {"weights": ref(base / "ranker.pt"),
                              "calibration": [entry["calibration"]["slope"], entry["calibration"]["intercept"]]},
                  "policy": {"weights": ref(run / "policy/heads.joblib")}}
        for arm, v in ddt["arms"].items():
            w = ref(run / "ddt" / arm / "ranker.pt")
            require(w["sha256"] == v["checkpoint_sha256"], "Fine-tuned checkpoint changed")
            by_arm[arm] = {"weights": w, "calibration": v["calibration"]}
        locked["models"][str(seed)] = by_arm
        for p in (base / "report.json", run / "ddt/manifest.json", run / "policy/policy.json"):
            locked["bindings"][p.relative_to(ROOT).as_posix()] = ref(p)
    for p in (validation, RUN6B / "independent_check.json", SOURCE / "split_manifest.json", CACHE / "data_manifest.json",
              CONFIG, ROOT / "configs/validation.json", DEV_AUDIT, *[ROOT / code for code in CODE]):
        locked["bindings"][p.relative_to(ROOT).as_posix()] = ref(p)
    path.parent.mkdir(parents=True, exist_ok=True)
    write(path, locked)
    print("FROZEN", locked["primary_comparison"], file_sha256(path), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    freeze(p.parse_args().out)
