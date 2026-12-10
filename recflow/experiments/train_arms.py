"""按时间生成样本外 DeepFM 分数，并训练等预算的 BCE/DDT 对照。"""

import argparse
from datetime import date, timedelta
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import expit
import torch

from recflow.artifacts import file_sha256
from recflow.features.encoding import ROOT, require
from recflow.models.rankers import Ranker
from recflow.experiments.train_ranker import bce, calibration, forward, load, predict


FOLDS = (
    ("2024-01-21", "2024-01-23", "2024-01-25", "2024-01-28"),
    ("2024-01-25", "2024-01-27", "2024-01-29", "2024-02-01"),
    ("2024-01-29", "2024-01-31", "2024-02-02", "2024-02-03"),
)


def export(day, score, slope, intercept, out):
    path = out / f"{day['day']}.npz"
    with path.open("xb") as f:
        np.savez(f, candidate_index=day["np"]["candidate_index"], logit=score,
                 probability=expit(score.astype(np.float64) * slope + intercept))
    return {"file": path.name, "sha256": file_sha256(path), "cache_day_sha256": day["sha256"], "rows": len(score)}


def save_report(out, data):
    with (out / "manifest.json").open("x", encoding="utf-8") as f:
        json.dump(data, f, indent=2, allow_nan=False)


def one_epoch(data, device, seed, batch_size=4096):
    torch.manual_seed(seed)
    rng = torch.Generator(device=device).manual_seed(seed)
    m = Ranker("deepfm").to(device)
    optimizer = torch.optim.AdamW(m.parameters(), lr=.002, weight_decay=.001, fused=device == "cuda")
    for d in data:
        x = d["tensor"]
        for idx in torch.randperm(len(x["labels"]), device=device, generator=rng).split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            bce(forward(m, x, idx), x["labels"][idx].float()).backward()
            optimizer.step()
    return m


def rolling(data, cache_sha, out, device, *, seed=42, folds=FOLDS, batch_size=4096, save_fold_weights=False):
    output = {"seed": seed, "cache_sha256": cache_sha, "script_sha256": file_sha256(Path(__file__)),
              "folds": [], "predictions": {}, "batch_size": batch_size}
    started = perf_counter()
    for number, (fit, cal, first, last) in enumerate(folds, start=1):
        require(date.fromisoformat(fit) + timedelta(days=2) <= date.fromisoformat(cal)
                and date.fromisoformat(cal) + timedelta(days=2) <= date.fromisoformat(first),
                "Rolling feedback delay broken")
        train = [d for d in data["train"] if d["day"] <= fit]
        calibrate = [d for d in data["train"] if d["day"] == cal]
        assess = [d for d in data["train"] if first <= d["day"] <= last]
        require(train and calibrate and assess, "Empty time fold")
        require([d["day"] for d in assess] == [(date.fromisoformat(first) + timedelta(days=i)).isoformat()
                for i in range((date.fromisoformat(last) - date.fromisoformat(first)).days + 1)], "OOF target dates differ")
        m = one_epoch(train, device, seed, batch_size)
        zcal = predict(m, calibrate, 8192)[0]
        slope, intercept = calibration(zcal, calibrate[0]["np"]["labels"])
        fold_report = dict(fit_through=fit, calibration_day=cal, first=first, last=last,
                           fit_days=[d["day"] for d in train], fit_rows=sum(len(d["np"]["labels"]) for d in train),
                           slope=slope, intercept=intercept)
        if save_fold_weights:
            checkpoint = out / f"fold_{number}.pt"
            torch.save({k: v.detach().cpu() for k, v in m.state_dict().items()}, checkpoint)
            fold_report["checkpoint"] = {"file": checkpoint.name, "sha256": file_sha256(checkpoint)}
        output["folds"].append(fold_report)
        for d, z in zip(assess, predict(m, assess, 8192)):
            require(d["day"] not in output["predictions"], "Overlapping held-out windows")
            output["predictions"][d["day"]] = export(d, z, slope, intercept, out)
        print("OOF", first, last, output["folds"][-1]["fit_rows"], flush=True)
    output["seconds"] = perf_counter() - started
    save_report(out, output)


def ddt_controls(data, cache_sha, out, plan_path, device, *, seed=42, reference=None, alpha=.25, strength=.05,
                 learning_rate=1e-4):
    from recflow.models.soft_topk import SoftTopK, candidate_distances, check_pair_logic, pair_reward

    device_obj = torch.device(device)
    unit = check_pair_logic(device_obj)
    reference = reference or ROOT / f"runs/rankers/deepfm_{seed}"
    report = json.loads((reference / "report.json").read_text(encoding="utf-8"))
    require(report["model"] == "deepfm" and report["seed"] == seed and report["training"]["cache_sha256"] == cache_sha and
            report["checkpoint_sha256"] == file_sha256(reference / "ranker.pt"), "DeepFM checkpoint binding")
    state = torch.load(reference / "ranker.pt", weights_only=True, map_location="cpu")
    train_days = {d["day"]: d for d in data["train"]}
    with np.load(plan_path, allow_pickle=False) as p:
        require(p["cache_sha256"].item() == cache_sha, "DDT plan cache binding")
        num_steps, day_names = len(p["days"]), p["days"]
        orders = []
        for step in range(num_steps):
            day = str(day_names[step])
            require(day in train_days and day <= "2024-02-03", "DDT batch outside training")
            rows, cats, authors = (p[f"{k}_{step}"] for k in ("row", "cat", "author"))
            np_data = train_days[day]["np"]
            require(rows.ndim == 2 and rows.shape == cats.shape == authors.shape and 4 <= rows.shape[1] <= 6
                    and ((0 <= rows) & (rows < len(np_data["request"]))).all()
                    and (np.diff(rows, axis=1) == 1).all()
                    and (np_data["length"][rows] == rows.shape[1]).all(), "Incomplete DDT request")
            articles = np_data["request"][rows]
            require(np.all(articles == articles[:, :1]) and len(np.unique(articles[:, 0])) == len(rows), "DDT request grouping")
            d = candidate_distances(np.where(cats > 0, cats, -1)[..., None], np.where(authors > 0, authors, -1), .5, .5)
            signature = sha256(day.encode() + rows.astype("<i8").tobytes() +
                               np_data["candidate_index"][rows].astype("<i8").tobytes()).hexdigest()
            orders.append((train_days[day]["tensor"], torch.as_tensor(rows, device=device),
                           torch.as_tensor(d, device=device), signature))
    result = {"seed": seed, "cache_sha256": cache_sha, "script_sha256": file_sha256(Path(__file__)),
              "initial_checkpoint_sha256": report["checkpoint_sha256"], "source_report_sha256": file_sha256(reference / "report.json"),
              "schedule_sha256": file_sha256(plan_path), "steps": num_steps, "ddt_alpha": alpha,
              "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
              "device": torch.cuda.get_device_name() if device == "cuda" else "cpu", "learning_rate": learning_rate,
              "soft_sort_strength": strength, "distance": "half category mismatch, half author mismatch; unknown similarity 0.5",
              "pair_logic": unit, "arms": {}}
    for name, weight in (("continued_bce", 0.), ("ddt", alpha)):
        torch.manual_seed(seed)
        m = Ranker("deepfm").to(device)
        m.load_state_dict(state)
        opt = torch.optim.AdamW(m.parameters(), lr=learning_rate, weight_decay=.001, fused=device == "cuda")
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        started = perf_counter()
        now = {"gradient_l2": [], "bce": [], "soft_reward": [], "batch_sha256": [],
               "initial_checkpoint_sha256": report["checkpoint_sha256"]}
        soft = SoftTopK(3, strength, device_obj)
        for step, (x, rows, distance, signature) in enumerate(orders):
            opt.zero_grad(set_to_none=True)
            logit = forward(m, x, rows.flatten()).reshape(rows.shape)
            error = bce(logit, x["labels"][rows].float())
            if weight:
                if step == 0:
                    paper = SoftTopK(3, 1e-4, device_obj)
                    small = pair_reward(paper.soft_weights(logit), distance).mean()
                    original_grad = torch.autograd.grad(small, logit, retain_graph=True)[0]
                    now["original_1e4_first_batch_logit_gradient_l2"] = float(original_grad.norm())
                reward = pair_reward(soft.soft_weights(logit), distance).mean()
                grad = torch.autograd.grad(reward, logit, retain_graph=True)[0]
                require(torch.isfinite(grad).all().item(), "DDT gradient nonfinite")
                now["gradient_l2"].append(grad.norm().item())
                now["soft_reward"].append(reward.item())
                error_total = error - weight * reward
            else:
                error_total = error
            error_total.backward()
            opt.step()
            now["bce"].append(error.item())
            now["batch_sha256"].append(signature)
        if device == "cuda":
            torch.cuda.synchronize()
        now["seconds_per_step"] = (perf_counter() - started) / num_steps
        now["peak_allocated_mib"] = torch.cuda.max_memory_allocated() / 2 ** 20 if device == "cuda" else None
        require(not weight or any(g > 0 for g in now["gradient_l2"]), "DDT gradient path inactive")
        arm = out / name
        arm.mkdir()
        torch.save({k: v.cpu() for k, v in m.state_dict().items()}, arm / "ranker.pt")
        m.load_state_dict(torch.load(arm / "ranker.pt", weights_only=True))
        cal, val = data["calibration"], data["validation"]
        slope, intercept = calibration(np.concatenate(predict(m, cal, 8192)), np.concatenate([d["np"]["labels"] for d in cal]))
        now["calibration"] = [slope, intercept]
        now["predictions"] = {d["day"]: export(d, z, slope, intercept, arm) for d, z in zip(val, predict(m, val, 8192))}
        now["checkpoint_sha256"] = file_sha256(arm / "ranker.pt")
        result["arms"][name] = now
        print(name, now["seconds_per_step"], now["peak_allocated_mib"], flush=True)
    save_report(out, result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("oof", "ddt"))
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    p.add_argument("--plan", type=Path)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--reference", type=Path)
    p.add_argument("--settings", type=Path, help="JSON for OOF folds, batch size and DDT settings")
    p.add_argument("--split-manifest", type=Path)
    p.add_argument("--protocol", type=Path)
    args = p.parse_args()
    require(args.mode != "ddt" or args.plan is not None, "DDT requires a fixed batch plan")
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    args.out.mkdir(parents=True, exist_ok=False)
    cfg = json.loads(args.settings.read_text(encoding="utf-8")) if args.settings else {}
    data, signature = load(args.cache, args.device, False, split_file=args.split_manifest, config_file=args.protocol)
    if args.mode == "oof":
        rolling(data, signature, args.out, args.device, seed=args.seed, folds=cfg.get("oof_folds", FOLDS),
                batch_size=cfg.get("oof_batch_size", 4096), save_fold_weights=bool(args.settings))
    else:
        ddt_controls(data, signature, args.out, args.plan, args.device, seed=args.seed, reference=args.reference,
                     alpha=cfg.get("ddt_alpha", .25), strength=cfg.get("soft_sort_strength", .05),
                     learning_rate=cfg.get("ddt_learning_rate", 1e-4))
