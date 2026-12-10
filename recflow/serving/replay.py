"""复用冻结的 RecFlow 策略，回放已备好特征的真实请求并压测本地 CPU 推理。"""

import argparse
import json
import os
from pathlib import Path
import platform
from time import perf_counter_ns

import joblib
import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_info, threadpool_limits

from recflow.rerank.baselines import uniform
from recflow.experiments.freeze import CACHE, SOURCE, authorized, read, ref, verify_lock, write
from recflow.evaluation.metrics import WEIGHTS, prediction_loss
from recflow.data.partitions import load_day
from recflow.features.encoding import ROOT, file_sha256, require
from recflow.models.portable import score
from recflow.rerank.swap import decide, enumerate_actions, estimate, resulting_order


class Replay:
    """标签与抗泄漏快照在离线阶段冻结，在线只查特征并推理。"""

    def __init__(self, lock_file, day):
        b = verify_lock(lock_file)
        models = b["models"]["42"]
        portable = ROOT / "runs/portable_deepfm"
        m = read(portable / "manifest.json")
        file = portable / "weights.npz"
        require(m["checkpoint_sha256"] == models["original"]["weights"]["sha256"] and
                m["weights_sha256"] == file_sha256(file), "Portable weights changed")
        with np.load(file, allow_pickle=False) as w:
            self.weights = dict(w)
        self.policy = joblib.load(authorized(models["policy"]["weights"]))
        self.slope, self.intercept = models["original"]["calibration"]
        self.parameters = b["arms"]["learned_fixed/native"]
        self.global_cap = b["decision"]["prediction_cap"]
        day_data = read(CACHE / "data_manifest.json")["paths"][day]
        source = read(SOURCE / "split_manifest.json")
        require(day_data["role"] == "validation", "Replay requires a development date")
        file = CACHE / day_data["file"]
        require(file_sha256(file) == day_data["sha256"], "Replay cache differs")
        c = load_day(SOURCE, source, day, ("candidates",))["candidates"]
        with np.load(file, allow_pickle=False) as x:
            require(np.array_equal(c["candidate_index"].to_numpy(), x["candidate_index"]), "Development order mismatch")
            self.ids, self.dense, self.hist, self.lookup, self.requests, length = (
                x[k] for k in ("ids", "dense", "history", "lookup", "request", "length"))
        self.videos, self.categories, self.authors = (c[k].to_numpy() for k in
                                                       ("video_id", "category_level_one", "author_id"))
        starts = np.flatnonzero(np.r_[True, self.requests[1:] != self.requests[:-1]])
        self.starts = {int(self.requests[j]): (int(j), int(length[j])) for j in starts}
        self.supported = [k for k, (_, n) in self.starts.items() if 4 <= n <= 6]
        self.narrow = [k for k, (_, n) in self.starts.items() if n < 4]
        self.wide = [k for k, (_, n) in self.starts.items() if n > 6]
        self.day = day
        self.portable_hash = m["weights_sha256"]

    def payload(self, request):
        start, size = self.starts[int(request)]
        return json.dumps({"request_id": int(request), "candidate_ids": self.videos[start:start + size].tolist()})

    def handle(self, payload):
        q = json.loads(payload)
        request = int(q["request_id"])
        start, width = self.starts[request]
        rows = slice(start, start + width)
        videos = self.videos[rows]
        require(videos.tolist() == sorted(q["candidate_ids"]), "Request must use its complete logged candidate set")
        ids, dense = self.ids[rows], self.dense[rows]
        cat, author = self.categories[rows], self.authors[rows]
        history = self.hist[self.lookup[start]]
        z = score(ids, dense, history, self.weights)
        p = expit(self.slope * z.astype(np.float64) + self.intercept)
        original = np.argsort(-z, kind="stable")[:3]
        result = original
        details = {"reason": "CANDIDATE_COUNT_FALLBACK", "feasible_actions": 0}
        if 4 <= width <= 6:
            cfg = self.parameters
            actions = enumerate_actions(z[None], p[None], cat[None], author[None], dense[None], ids[None],
                                        history[None], self.global_cap)
            actions.feasible &= actions.loss <= cfg["cap"] + 1e-12
            details["feasible_actions"] = int(actions.feasible.sum())
            params = cfg["parameters"]
            if uniform([request], 1203)[0] >= cfg["thin"]:
                details["reason"] = "THINNING_FALLBACK"
            elif not actions.feasible.any():
                details["reason"] = "NO_SWAP_WITHIN_BUDGET"
            else:
                estimates = estimate(actions, self.policy)
                pick = decide(actions, estimates, min_gain=params["minimum"], risk_penalty=params["risk_penalty"],
                              risk_cap=params["risk_cap"])
                idx = int(pick[0])
                details["reason"] = "NO_ACTION_MEETS_GAIN_AND_RISK_RULES"
                if idx >= 0:
                    result = resulting_order(actions, pick)[0]
                    details.update(reason="EXPECTED_GAIN_AND_RISK_PASS", slot=int(actions.slot[idx] + 1),
                                   incoming=int(videos[actions.incoming[0, idx]]),
                                   outgoing=int(videos[actions.outgoing[0, idx]]),
                                   estimates={k: float(v[0, idx]) for k, v in estimates.items()})
        loss = float(prediction_loss(result[None], original[None], p[None])[0])
        require(loss <= self.parameters["cap"] + 1e-12 and result[0] == original[0], "Invalid online choice")
        w = WEIGHTS[:len(original)]
        return json.dumps({"day": self.day, "request_id": request, "candidate_count": width,
                           "history_size": int(np.count_nonzero(history[:, 2])),
                           "candidates": [{"video_id": int(v), "category": int(c), "author": int(a),
                                           "predicted_long_view": float(prob)} for v, c, a, prob in zip(videos, cat, author, p)],
                           "original": videos[original].tolist(), "recommended": videos[result].tolist(),
                           "utility_before": float(p[original] @ w), "utility_after": float(p[result] @ w),
                           "predicted_utility_loss": loss, "budget": self.parameters["cap"], **details}, allow_nan=False)


def benchmark(replay, *, reps, warmup):
    rng = np.random.default_rng(42)
    result = {}
    for label, pool in (("all_request_mix", list(replay.starts)), ("eligible_only", replay.supported)):
        payloads = [replay.payload(k) for k in rng.choice(pool, size=reps + warmup, replace=True)]
        for payload in payloads[:warmup]:
            replay.handle(payload)
        durations = []
        begin = perf_counter_ns()
        for payload in payloads[warmup:]:
            start = perf_counter_ns()
            replay.handle(payload)
            durations.append(perf_counter_ns() - start)
        elapsed = (perf_counter_ns() - begin) / 1e9
        result[label] = {"requests": reps, "warmup": warmup, "wall_seconds": elapsed, "requests_per_second": reps / elapsed,
                         "latency_ms": dict(zip(("p50", "p95", "p99"),
                                                np.percentile(durations, (50, 95, 99)).astype(float) / 1e6))}
    return result


def verify_portable(replay):
    base = ROOT / "runs/rankers/deepfm_42"
    r = read(base / "report.json")["predictions"][replay.day]
    path = base / r["file"]
    require(file_sha256(path) == r["sha256"], "Development logits changed")
    with np.load(path, allow_pickle=False) as f:
        z = f["logit"]
    rng = np.random.default_rng(42)
    max_error, top3_identical = 0., 0
    for key in rng.choice(list(replay.starts), size=512, replace=False):
        first, width = replay.starts[int(key)]
        rows = slice(first, first + width)
        found = score(replay.ids[rows], replay.dense[rows], replay.hist[replay.lookup[first]], replay.weights)
        max_error = max(max_error, float(np.abs(found - z[rows]).max()))
        top3_identical += int(np.array_equal(np.argsort(-found, kind="stable")[:3], np.argsort(-z[rows], kind="stable")[:3]))
    return {"requests": 512, "max_logit_error_vs_development_gpu": max_error, "identical_top3": top3_identical}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", type=Path, required=True)
    parser.add_argument("--day", default="2024-02-10")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--request", type=int)
    mode.add_argument("--benchmark", type=Path)
    parser.add_argument("--reps", type=int, default=10000)
    parser.add_argument("--warmup", type=int, default=200)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        replay = Replay(args.freeze.resolve(), args.day)
        if args.request is not None:
            print(json.dumps(json.loads(replay.handle(replay.payload(args.request))), indent=2, ensure_ascii=False))
            return
        require(args.reps > 0 and args.warmup >= 0, "Expected positive measurements and nonnegative warmup")
        examples = {}
        rng = np.random.default_rng(42)
        for k in rng.choice(replay.supported, size=4096, replace=False):
            response = json.loads(replay.handle(replay.payload(k)))
            examples.setdefault(response["reason"], response)
            if len(examples) >= 3:
                break
        for pool in (replay.narrow, replay.wide):
            response = json.loads(replay.handle(replay.payload(pool[0])))
            examples[f"{response['reason']}_{response['candidate_count']}"] = response
        require("EXPECTED_GAIN_AND_RISK_PASS" in examples and "NO_ACTION_MEETS_GAIN_AND_RISK_RULES" in examples,
                "Missing changed and safe refusal examples")
        args.benchmark.mkdir(parents=True, exist_ok=False)
        write(args.benchmark / "examples.json", examples)
        write(args.benchmark / "benchmark.json", {"freeze": ref(args.freeze.resolve()), "code": ref(Path(__file__).resolve()),
                                                  "checkpoint_seed": 42, "portable_sha256": replay.portable_hash,
                                                  "os": platform.platform(), "cpu": os.environ.get("PROCESSOR_IDENTIFIER"),
                                                  "cpu_logical_cores": os.cpu_count(), "concurrency": 1,
                                                  "native_thread_pools": threadpool_info(), "scope": "JSON to JSON with in-memory lookup",
                                                  "day": args.day, "parity": verify_portable(replay),
                                                  "results": benchmark(replay, reps=args.reps, warmup=args.warmup)})


if __name__ == "__main__":
    main()
