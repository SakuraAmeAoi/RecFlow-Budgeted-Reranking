"""在冻结 RecFlow 开发输入上训练、选 checkpoint、校准并导出逐候选分数。"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
import torch
from torch.nn.functional import binary_cross_entropy_with_logits as bce

from recflow.artifacts import file_sha256
from recflow.evaluation.group_auc import auc_by_group
from recflow.evaluation.metrics import WEIGHTS
from recflow.features.encoding import ROOT, SOURCE, require
from recflow.models.rankers import MODELS, Ranker


def logloss(y, logit):
    return float(np.logaddexp(0, (1 - 2 * y) * logit).mean())


def calibration(logit, y):
    """仿射 logit 校准。斜率为正，使精排顺序保持不变。"""
    x = logit.astype(np.float64)
    def objective(param):
        z = param[0] * x + param[1]
        error = expit(z) - y
        return logloss(y, z), np.array([(error * x).mean(), error.mean()])
    fit = minimize(objective, [1., 0.], jac=True, method="L-BFGS-B",
                   bounds=[(1e-4, None), (None, None)], options={"ftol": 1e-12})
    require(fit.success and np.isfinite(fit.x).all(), "Calibration fit failed")
    return fit.x.tolist()


def ndcg_days(days, logits):
    users, values, short, cold = [], [], [], []
    for day, scores in zip(days, logits):
        c = day["np"]
        request = c["request"]
        starts = np.r_[0, 1 + np.flatnonzero(request[1:] != request[:-1])]
        n = c["length"][starts]
        require(np.array_equal(n, np.diff(np.r_[starts, len(scores)])), "Incomplete request")
        for m in (4, 5, 6):
            offsets = starts[n == m]
            idx = offsets[:, None] + np.arange(m)
            y = c["labels"][idx]
            good = y.sum(1) > 0
            y = y[good]
            rank = np.argsort(-scores[idx][good], axis=1, kind="stable")[:, :3]
            dcg = np.take_along_axis(y, rank, axis=1) @ WEIGHTS
            ideal = (np.arange(3) < y.sum(1, keepdims=True)) @ WEIGHTS
            user_index = offsets[good]
            hist = c["history"][c["lookup"][user_index], :, 2]
            h = (hist != 0).sum(1)
            users.append(c["user"][user_index])
            values.append(dcg / ideal)
            short.append((h > 0) & (h < 20))
            cold.append(h == 0)
    users, values, short, cold = map(np.concatenate, (users, values, short, cold))
    result = {}
    for key, mask in (("all_positive_primary", np.ones(len(cold), bool)), ("empty_history", cold),
                      ("one_to_nineteen", short), ("twenty", ~(cold | short))):
        u, ix = np.unique(users[mask], return_inverse=True)
        by_user = np.bincount(ix, weights=values[mask]) / np.bincount(ix)
        result[key] = {"requests": int(mask.sum()), "users": len(u), "request_mean": float(values[mask].mean()) if len(u) else None,
                       "equal_user_mean": float(by_user.mean()) if len(u) else None}
    by_user = np.bincount(np.unique(users, return_inverse=True)[1], weights=values)
    denom = np.bincount(np.unique(users, return_inverse=True)[1])
    return result, (np.unique(users), by_user / denom)


def probability_metrics(y, z):
    p = expit(z.astype(np.float64))
    bins = np.minimum((p * 10).astype(int), 9)
    parts = []
    for i in range(10):
        mask = bins == i
        parts.append({"n": int(mask.sum()), "p": float(p[mask].mean()) if mask.any() else None,
                      "rate": float(y[mask].mean()) if mask.any() else None})
    return {"logloss": logloss(y, z), "brier": float(np.mean((p - y) ** 2)),
            "ece10": sum(b["n"] * abs(b["p"] - b["rate"]) for b in parts if b["n"]) / len(y),
            "predicted_mean": float(p.mean()), "observed_rate": float(y.mean()), "bins": parts}


def load(cache, device, smoke, *, split_file=None, config_file=None):
    path = cache / "data_manifest.json"
    info = json.loads(path.read_text(encoding="utf-8"))
    split_file = split_file or SOURCE / "split_manifest.json"
    config_file = config_file or ROOT / "configs/protocol.json"
    split = json.loads(split_file.read_text(encoding="utf-8"))
    cfg = json.loads(config_file.read_text(encoding="utf-8"))
    require(info["split_sha256"] == file_sha256(split_file) and info["protocol_sha256"] == file_sha256(config_file),
            "Cache is for a different frozen protocol")
    require(info["data_code_sha256"] == file_sha256(ROOT / "recflow/features/encoding.py"), "Rerun data encoding with frozen code")
    roles = {"train": "fit_parameters", "validation": "select_policy", "calibration": "fit_calibrator"}
    out = {role: [] for role in roles}
    for day, record in info["paths"].items():
        role = record["role"]
        require(role == split["days"][day]["partition"] and day <= cfg["selection_label_cutoffs_inclusive"][roles[role]],
                "Incorrect scope or label cutoff")
        if smoke and (out[role] or (role == "train" and day < "2024-01-16")):
            continue
        file = cache / record["file"]
        require(file_sha256(file) == record["sha256"], f"Cache hash mismatch: {day}")
        with np.load(file, allow_pickle=False) as arrays:
            data = {key: arrays[key] for key in arrays.files}
        require(len(data["labels"]) == record["rows"], "Cache row counts differ")
        if smoke and role == "train":
            data = {key: val if key == "history" else val[:65536] for key, val in data.items()}
        tensors = {key: torch.as_tensor(data[key], device=device) for key in ("ids", "dense", "history", "lookup", "labels")}
        out[role].append({"day": day, "tensor": tensors, "np": data, "sha256": record["sha256"]})
    require(all(out.values()), "Empty train, calibration, or validation")
    return out, file_sha256(path)


def forward(model, x, i):
    return model(x["ids"][i], x["dense"][i], x["history"][x["lookup"][i]])


@torch.inference_mode()
def predict(model, days, batch):
    model.eval()
    return [torch.cat([forward(model, x, slice(first, first + batch)).detach()
             for first in range(0, len(x["labels"]), batch)]).cpu().numpy()
            for x in (day["tensor"] for day in days)]


def train_one(args, model_type, seed, data, cache_sha):
    rng = np.random.default_rng(seed)
    device = args.device
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(seed)
    shuffle = torch.Generator(device=device).manual_seed(seed)
    model = Ranker(model_type).to(device)
    lr = .01 if model_type == "logistic" else .002
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.001, fused=device == "cuda")
    validation, cal = data["validation"], data["calibration"]
    yval = np.concatenate([x["np"]["labels"] for x in validation])
    ycal = np.concatenate([x["np"]["labels"] for x in cal])
    records, best, state = [], float("inf"), None
    for epoch in range(1, args.epochs + 1):
        model.train()
        started = perf_counter()
        sum_loss = torch.zeros((), device=device)
        rows = 0
        for d in rng.permutation(len(data["train"])):
            x = data["train"][d]["tensor"]
            perm = torch.randperm(len(x["labels"]), generator=shuffle, device=device)
            for idx in perm.split(args.batch):
                optimizer.zero_grad(set_to_none=True)
                loss = bce(forward(model, x, idx), x["labels"][idx].float())
                loss.backward()
                optimizer.step()
                sum_loss += loss.detach() * len(idx)
                rows += len(idx)
        train_bce = sum_loss.item() / rows
        seconds = perf_counter() - started
        z = np.concatenate(predict(model, validation, args.batch * 2))
        require(np.isfinite(z).all(), "Nonfinite validation logits")
        validation_loss = logloss(yval, z)
        records.append({"epoch": epoch, "train_bce": train_bce, "val_logloss": validation_loss, "train_seconds": seconds,
                        "training_rows": rows, "training_rows_per_second": rows / seconds})
        print(model_type, seed, json.dumps(records[-1]), flush=True)
        if validation_loss < best:
            best, best_epoch = validation_loss, epoch
            state = {key: val.detach().cpu().clone() for key, val in model.state_dict().items()}
            best_logits = z
    run = args.out / f"{model_type}_{seed}"
    run.mkdir(parents=True, exist_ok=False)
    checkpoint = run / "ranker.pt"
    torch.save(state, checkpoint)
    model.load_state_dict(torch.load(checkpoint, weights_only=True))
    val_logits = predict(model, validation, args.batch * 2)
    z = np.concatenate(val_logits)
    require(np.array_equal(z, best_logits), "Checkpoint reload changed predictions")
    cx = np.concatenate(predict(model, cal, args.batch * 2))
    slope, intercept = calibration(cx, ycal)
    yuser = np.concatenate([x["np"]["user"] for x in validation])
    _, auc = auc_by_group(yval, z, np.zeros_like(yuser))
    user_ids, by_user = auc_by_group(yval, z, yuser)
    ndcg, ndcg_user = ndcg_days(validation, val_logits)
    np.savez(run / "user_scores.npz", gauc_user=user_ids, auc=by_user, ndcg_user=ndcg_user[0], ndcg=ndcg_user[1])
    predictions = {}
    for sample, logits in zip(validation, val_logits):
        file = run / f"validation_{sample['day']}.npz"
        np.savez(file, candidate_index=sample["np"]["candidate_index"], logit=logits,
                 probability=expit(logits.astype(np.float64) * slope + intercept))
        predictions[sample["day"]] = {"file": file.name, "sha256": file_sha256(file),
                                      "cache_day_sha256": sample["sha256"], "rows": len(logits)}
    report = {"model": model_type, "seed": seed, "checkpoint_sha256": file_sha256(checkpoint), "selected_epoch": best_epoch,
              "parameter_count": sum(p.numel() for p in model.parameters()), "epochs": records,
              "training": {"batch_size": args.batch, "optimizer": "AdamW", "lr": lr, "weight_decay": .001,
                           "code_model_sha256": file_sha256(ROOT / "recflow/models/rankers.py"),
                           "code_runner_sha256": RUNNER_SHA, "cache_sha256": cache_sha},
              "device": torch.cuda.get_device_name() if device == "cuda" else device, "torch": torch.__version__,
              "cuda_peak_allocated_mib": torch.cuda.max_memory_allocated() / 1024 ** 2 if device == "cuda" else None,
              "calibration": {"type": "positive affine logit", "slope": slope, "intercept": intercept, "rows": len(ycal)},
              "validation": {"rows": len(yval), "users": len(np.unique(yuser)), "auc": float(auc[0]),
                             "gauc": float(by_user.mean()), "gauc_users": len(user_ids), "ndcg": ndcg,
                             "raw": probability_metrics(yval, z),
                             "calibrated": probability_metrics(yval, z.astype(np.float64) * slope + intercept)},
              "predictions": predictions, "reload_matches": True}
    (run / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(model_type, seed, "selected", best_epoch, "AUC", auc[0], "GAUC", by_user.mean(),
          "NDCG", ndcg["all_positive_primary"]["equal_user_mean"], "ECE",
          report["validation"]["calibrated"]["ece10"], flush=True)


RUNNER_SHA = file_sha256(Path(__file__))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch", type=int, default=4096)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    require(args.device != "cuda" or torch.cuda.is_available(), "CUDA not available")
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    data, cache_sha = load(args.cache, args.device, args.smoke)
    args.out.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        for model in args.models:
            train_one(args, model, seed, data, cache_sha)


if __name__ == "__main__":
    main()
