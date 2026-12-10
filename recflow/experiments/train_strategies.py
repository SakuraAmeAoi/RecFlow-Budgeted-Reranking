"""验证期多种子入口。每个阶段验收成功后再公布，并支持按阶段续跑。"""

import argparse
from datetime import date, timedelta
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from uuid import uuid4

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from recflow.artifacts import file_sha256
from recflow.evaluation.compare_training import run as evaluate_ddt
from recflow.data.partitions import ROOT, load_day
from recflow.features.encoding import to_input
from recflow.rerank.swap import FEATURE_NAMES, decide, enumerate_actions, estimate, resulting_order
from recflow.experiments.train_policy import CHECK, SELECT, batches, evaluate, read, require, smoke, write


STAGES = ("oof", "ddt", "policy", "verify")
ROLES = {"train": "fit_parameters", "calibration": "fit_calibrator", "validation": "select_policy"}
SOURCES = ("recflow/experiments/train_strategies.py", "recflow/experiments/train_arms.py", "recflow/experiments/train_policy.py", "recflow/evaluation/compare_training.py",
           "recflow/experiments/train_ranker.py", "recflow/models/rankers.py", "recflow/features/encoding.py", "recflow/rerank/swap.py",
           "recflow/data/partitions.py", "recflow/evaluation/metrics.py", "recflow/models/soft_topk.py")


def checked(path, digest):
    require(file_sha256(path) == digest, f"SHA-256 mismatch: {path.name}")


def scope(roles, wanted):
    return tuple(d for d, entry in roles.items() if entry["role"] == wanted)


def verify_score(origin, day, entry, cache_record, expected_index, filename):
    require(entry["file"] == filename and entry["cache_day_sha256"] == cache_record["sha256"] and
            entry["rows"] == len(expected_index), f"Wrong score provenance: {day}")
    path = origin / filename
    checked(path, entry["sha256"])
    with np.load(path, allow_pickle=False) as data:
        index, logit, p = (data[key] for key in ("candidate_index", "logit", "probability"))
    require(np.array_equal(index, expected_index) and logit.shape == p.shape == index.shape and
            np.isfinite(logit).all() and ((0 <= p) & (p <= 1)).all(), f"Score/candidate mismatch: {day}")


class Inputs:
    def __init__(self, settings):
        self.settings = settings.resolve()
        self.cfg = cfg = read(self.settings)
        self.cache = ROOT / cfg["cache"]
        self.source = ROOT / cfg["source"]
        self.protocol = ROOT / cfg["protocol"]
        self.rankers = ROOT / cfg["rankers"]
        self.plan = ROOT / cfg["plan"]
        self.split_file = self.source / "split_manifest.json"
        self.files = read(self.cache / "data_manifest.json")["paths"]
        self.fixed = read(self.split_file)
        self.frozen = read(self.protocol)
        self.val_days = (*SELECT, *CHECK)
        self.base = {}
        self.aligned = {}
        self.inputs = {}

    def cache_indices(self, day):
        if day in self.aligned:
            return self.aligned[day]
        with np.load(self.cache / self.files[day]["file"], allow_pickle=False) as data:
            return data["candidate_index"]

    def ref(self, seed):
        return self.rankers / f"deepfm_{seed}"

    def preflight(self):
        cache_file = self.cache / "data_manifest.json"
        cache_meta = read(cache_file)
        self.digest = file_sha256(cache_file)
        checked(self.split_file, cache_meta["split_sha256"])
        checked(self.protocol, cache_meta["protocol_sha256"])
        checked(ROOT / "recflow/features/encoding.py", cache_meta["data_code_sha256"])
        cut = self.frozen["selection_label_cutoffs_inclusive"]
        require(self.fixed["schedule_inclusive"]["test"] == ["2024-02-12", "2024-02-18"], "Holdout boundary changed")
        expected = {day: entry["partition"] for day, entry in self.fixed["days"].items()
                    if entry["partition"] in ROLES and day <= cut[ROLES[entry["partition"]]]}
        require(expected == {d: r["role"] for d, r in self.files.items()} and
                scope(self.files, "validation") == self.val_days, "Unexpected development dates")
        for day, item in self.files.items():
            require(day < "2024-02-12" and item["file"] == f"{day}.npz", "Cache path outside development")
            checked(self.cache / item["file"], item["sha256"])
            if item["role"] == "validation":
                candidate = load_day(self.source, self.fixed, day, ("candidates", "feedback"))["candidates"]
                with np.load(self.cache / item["file"], allow_pickle=False) as data:
                    index = data["candidate_index"]
                    for name, column in (("candidate_index", "candidate_index"), ("request", "request_id"),
                                         ("user", "user_id"), ("length", "candidate_count")):
                        require(np.array_equal(data[name], candidate[column].to_numpy()), f"Frozen candidates differ: {name}")
                    require(np.array_equal(data["ids"], to_input(candidate)), "Frozen encoded candidate IDs differ")
                self.aligned[day] = index
        for seed in self.cfg["seeds"]:
            ref = self.ref(seed)
            report = read(ref / "report.json")
            require(report["seed"] == seed and report["model"] == "deepfm" and
                    report["training"]["cache_sha256"] == self.digest and set(report["predictions"]) == set(self.val_days),
                    f"Wrong reference for seed {seed}")
            checked(ref / "ranker.pt", report["checkpoint_sha256"])
            for day, entry in report["predictions"].items():
                verify_score(ref, day, entry, self.files[day], self.aligned[day], f"validation_{day}.npz")
            self.base[seed] = report
        require(len({v["checkpoint_sha256"] for v in self.base.values()}) == len(self.base),
                "Two initialization seeds unexpectedly point to the same checkpoint")
        self.target_days = self.check_folds()
        self.schedule = self.check_plan()
        self.inputs = {"config_sha256": file_sha256(self.settings), "cache_sha256": self.digest,
                       "plan_sha256": file_sha256(self.plan), "split_sha256": file_sha256(self.split_file),
                       "protocol_sha256": file_sha256(self.protocol),
                       "code": {name: file_sha256(ROOT / name) for name in SOURCES},
                       "ddt_objective_sha256": file_sha256(ROOT / "recflow/models/soft_topk.py"),
                       "rankers": {str(seed): file_sha256(self.ref(seed) / "report.json") for seed in self.base}}
        return {"status": "PASS", **self.inputs,
                "fit_days": list(scope(self.files, "train")), "calibration_days": list(scope(self.files, "calibration")),
                "validation_days": list(self.val_days), "oof_scored_days": list(self.target_days),
                "validation_candidates": sum(len(x) for x in self.aligned.values()),
                "ddt_steps": len(self.schedule), "holdout_files_opened": 0}

    def check_folds(self):
        included = []
        for fit, cal, first, last in self.cfg["oof_folds"]:
            f, c, a, b = map(date.fromisoformat, (fit, cal, first, last))
            require(f + timedelta(days=2) <= c and c + timedelta(days=2) <= a <= b, "OOF feedback delay broken")
            days = [(a + timedelta(days=i)).isoformat() for i in range((b - a).days + 1)]
            require(all(self.files[d]["role"] == "train" for d in [fit, cal, *days]), "OOF outside training")
            included += days
        require(included and included == sorted(set(included)), "Unsorted or overlapping OOF windows")
        return tuple(included)

    def check_plan(self):
        signatures, buffers = [], {}
        with np.load(self.plan, allow_pickle=False) as p:
            require(p["cache_sha256"].item() == self.digest and len(p["days"]) == self.cfg["expected_ddt_steps"],
                    "Unexpected paired training plan")
            for step, raw_day in enumerate(p["days"]):
                day = str(raw_day)
                require(day in self.target_days and self.files[day]["role"] == "train", "Paired plan outside train window")
                if day not in buffers:
                    frozen = load_day(self.source, self.fixed, day, ("candidates",))["candidates"]
                    with np.load(self.cache / self.files[day]["file"], allow_pickle=False) as data:
                        ci, size, req = (data[k] for k in ("candidate_index", "length", "request"))
                    buffers[day] = (ci, size, req, frozen["category_level_one"].to_numpy()[ci],
                                    frozen["author_id"].to_numpy()[ci])
                ci, size, req, cat, author = buffers[day]
                rows = p[f"row_{step}"]
                require(rows.ndim == 2 and len(rows) == self.cfg["expected_ddt_groups_per_step"] and
                        4 <= rows.shape[1] <= 6 and ((rows >= 0) & (rows < len(size))).all(),
                        "Plan request dimensions changed")
                require((np.diff(rows, axis=1) == 1).all() and (size[rows] == rows.shape[1]).all()
                        and (req[rows] == req[rows[:, :1]]).all() and len(np.unique(req[rows[:, 0]])) == len(rows)
                        and np.array_equal(cat[rows], p[f"cat_{step}"]) and np.array_equal(author[rows], p[f"author_{step}"]),
                        "Plan duplicates, alignment or metadata")
                signatures.append(sha256(day.encode() + rows.astype("<i8").tobytes() + ci[rows].astype("<i8").tobytes()).hexdigest())
        return signatures

    def check_oof(self, output, seed):
        manifest = read(output / "manifest.json")
        require(manifest["seed"] == seed and manifest["cache_sha256"] == self.digest and
                tuple(manifest["predictions"]) == self.target_days, "Wrong OOF manifest")
        require(len(manifest["folds"]) == len(self.cfg["oof_folds"]), "Missing fold")
        for report, fold in zip(manifest["folds"], self.cfg["oof_folds"]):
            require([report[k] for k in ("fit_through", "calibration_day", "first", "last")] == fold and
                    report["fit_days"] == [d for d in scope(self.files, "train") if d <= fold[0]], "OOF fitted on wrong dates")
            checked(output / report["checkpoint"]["file"], report["checkpoint"]["sha256"])
        for day, ref in manifest["predictions"].items():
            verify_score(output, day, ref, self.files[day], self.cache_indices(day), f"{day}.npz")

    def check_ddt(self, output, seed):
        manifest = read(output / "manifest.json")
        original = self.base[seed]["checkpoint_sha256"]
        require(manifest["seed"] == seed and manifest["initial_checkpoint_sha256"] == original and
                manifest["schedule_sha256"] == self.inputs["plan_sha256"] and manifest["steps"] == len(self.schedule),
                "Wrong paired start or updates")
        require(set(manifest["arms"]) == {"continued_bce", "ddt"}, "Missing paired arm")
        for arm, report in manifest["arms"].items():
            require(report["initial_checkpoint_sha256"] == original and report["batch_sha256"] == self.schedule
                    and len(report["bce"]) == len(self.schedule) and np.isfinite(report["bce"]).all()
                    and tuple(report["predictions"]) == self.val_days, f"Different execution in {arm}")
            count = len(self.schedule) if arm == "ddt" else 0
            grad = np.asarray(report["gradient_l2"])
            require(len(grad) == count and np.isfinite(grad).all() and (not count or (grad > 0).any()), f"Inactive gradient in {arm}")
            checked(output / arm / "ranker.pt", report["checkpoint_sha256"])
            for day, entry in report["predictions"].items():
                verify_score(output / arm, day, entry, self.files[day], self.aligned[day], f"{day}.npz")
        return manifest


def inventory(folder):
    return {p.relative_to(folder).as_posix(): file_sha256(p) for p in sorted(folder.rglob("*"))
            if p.is_file() and p != folder / "completed.json"}


def guarded_stage(seed_root, stage, key, resume, worker):
    final = seed_root / stage
    if final.exists():
        require(resume, f"{stage} already exists; use --resume")
        known = read(final / "completed.json")
        require(known["binding"] == key and inventory(final) == known["files"], f"Incompatible or damaged stage: {stage}")
        print(f"REUSE {seed_root.name}/{stage}", flush=True)
        return
    attempt = seed_root / "attempts" / f"{stage}-{uuid4().hex}"
    attempt.mkdir(parents=True, exist_ok=False)
    payload = attempt / "payload"
    started = perf_counter()
    try:
        worker(payload, attempt / "worker.log")
        files = inventory(payload)
        require(files, "Completed stage has no artifacts")
        write(payload / "completed.json", {"binding": key, "files": files, "seconds": perf_counter() - started})
        payload.rename(final)
    except Exception as error:
        write(attempt / "failed.json", {"stage": stage, "binding": key, "error": str(error)})
        raise
    print(f"PASS {seed_root.name}/{stage}", flush=True)


def cpu_verification(spec, seed, home, output):
    output.mkdir()
    ddt = spec.check_ddt(home / "ddt", seed)
    base = spec.base[seed]
    pol = read(home / "policy/policy.json")
    rep = read(home / "policy/report.json")
    require(pol["seed"] == rep["seed"] == seed and
            pol["source_checkpoint"] == base["checkpoint_sha256"] and
            pol["score_source_report_sha256"] == spec.inputs["rankers"][str(seed)] and
            rep["train_score_manifest_sha256"] == file_sha256(home / "oof/manifest.json"),
            "Wrong policy seed or upstream predictions")
    checked(home / "policy/heads.joblib", pol["model_sha256"])
    model = joblib.load(home / "policy/heads.joblib")
    validation = list(batches(CHECK[0], base["predictions"][CHECK[0]], spec.ref(seed), read(spec.cache / "data_manifest.json"),
                              spec.fixed, cache_dir=spec.cache, source_dir=spec.source))
    with threadpool_limits(limits=4):
        for b in validation:
            b.prediction = estimate(b.actions, model)
            unknown = b.actions.features[..., FEATURE_NAMES.index("replacement_category_known")] == 0
            require((b.prediction["probability_category_gain"][unknown] == 0).all(), "Unknown category gain")
        params = pol["parameters"]
        replay = evaluate(validation, lambda b: decide(b.actions, b.prediction, **params) if params else np.full(len(b.users), -1), True)
    require(replay == rep["validation"]["learned_policy"]["later_validation"], "Saved policy replay mismatch")
    evaluate_ddt(home / "ddt", spec.plan, reference=spec.ref(seed), cache_dir=spec.cache,
                 source_dir=spec.source, output=output / "ddt_evaluation.json")
    grad = np.asarray(ddt["arms"]["ddt"]["gradient_l2"])
    write(output / "acceptance.json", {"status": "PASS", "seed": seed, "checkpoint_sha256": base["checkpoint_sha256"],
                                       "oof_days": spec.target_days, "ddt_batches_equal": True, "ddt_steps": len(grad),
                                       "ddt_nonzero_gradient_steps": int((grad > 0).sum()), "device": ddt["device"],
                                       "policy_reload_replay": replay, "holdout_files_opened": 0})


def edge_smoke():
    smoke()
    # Equal logits must resolve according to the incoming, frozen video-ID order.
    s = np.full((1, 4), .5)
    unknown = np.zeros((1, 4), dtype=np.int64)
    action = enumerate_actions(s, s, unknown, unknown, np.zeros((1, 4, 12)), np.zeros((1, 4, 4), np.int64),
                               np.zeros((1, 20, 3), np.int64))
    require(action.base.tolist() == [[0, 1, 2]] and action.feasible.all(), "Tie/cold-start fixture")
    class Constant:
        classes_ = np.asarray([-1, 0, 1])
        def predict_proba(self, x):
            return np.tile([.1, .4, .5], (len(x), 1))
    pred = estimate(action, {key: Constant() for key in ("category", "relevance")})
    choice = decide(action, pred, .01, 0., .3)
    require(choice.tolist() == [-1] and resulting_order(action, choice).tolist() == [[0, 1, 2]],
            "Unknown-category action should keep raw order")


def wsl_path(path):
    path = Path(path).resolve()
    require(path.drive and len(path.drive) == 2 and path.drive[1] == ":", "WSL needs a mapped drive path")
    return f"/mnt/{path.drive[0].lower()}/" + "/".join(path.parts[1:])


def worker_command(spec, stage, seed, output, args):
    module = "recflow.experiments.train_policy" if stage == "policy" else "recflow.experiments.train_arms"
    use_wsl = os.name == "nt" and stage in ("oof", "ddt") and args.wsl_python is not None
    p = wsl_path if use_wsl else lambda value: str(Path(value).resolve())
    command = (["wsl.exe", "-d", args.wsl_distro, "--cd", p(ROOT), "--", args.wsl_python]
               if use_wsl else [sys.executable]) + ["-B", "-u", "-m", module]
    if stage in ("oof", "ddt"):
        command += [stage, "--device", args.device, "--split-manifest", p(spec.split_file)]
        if stage == "ddt":
            command += ["--plan", p(spec.plan)]
    else:
        command += ["--source", p(spec.source), "--oof", p(output.parents[2] / "oof")]
    return command + ["--seed", str(seed), "--reference", p(spec.ref(seed)), "--cache", p(spec.cache),
                      "--out", p(output), "--settings", p(spec.settings), "--protocol", p(spec.protocol)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("preflight", "run"))
    parser.add_argument("--config", type=Path, default=ROOT / "configs/training.json")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--until", choices=STAGES, default="verify")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--wsl-distro", default="Ubuntu-24.04")
    parser.add_argument("--wsl-python")
    args = parser.parse_args()
    spec = Inputs(args.config)
    edge_smoke()
    manifest = spec.preflight()
    seeds = args.seeds or spec.cfg["seeds"]
    require(len(seeds) == len(set(seeds)) and set(seeds) <= set(spec.cfg["seeds"]), "Unregistered or duplicate seed")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    record = out / "inputs.json"
    if record.exists():
        require(read(record) == manifest, "Run inputs changed; use a new output directory")
    else:
        write(record, manifest)
    print(f"PASS inputs, seeds {spec.cfg['seeds']}; {manifest['validation_candidates']} shared validation candidates", flush=True)
    if args.mode == "preflight":
        return
    for seed in seeds:
        seed_root = out / f"seed_{seed}"
        for stage in STAGES[:STAGES.index(args.until) + 1]:
            upstream = {"policy": ("oof",), "verify": ("oof", "ddt", "policy")}.get(stage, ())
            key = {"seed": seed, "inputs_sha256": file_sha256(record), "device": args.device,
                   "upstream": {s: file_sha256(seed_root / s / "completed.json") for s in upstream}}
            def task(payload, log):
                if stage == "verify":
                    cpu_verification(spec, seed, seed_root, payload)
                    return
                command = worker_command(spec, stage, seed, payload, args)
                with log.open("xb") as handle:
                    subprocess.run(command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT, check=True)
                if stage == "oof":
                    spec.check_oof(payload, seed)
                elif stage == "ddt":
                    spec.check_ddt(payload, seed)
                else:
                    require(read(payload / "report.json")["seed"] == seed, "Policy seed differs")
            guarded_stage(seed_root, stage, key, args.resume, task)


if __name__ == "__main__":
    main()
