"""将冻结候选转为可共享的精排输入。同一请求整体抽样。"""

import argparse
from datetime import date, timedelta
import json
from pathlib import Path

import numpy as np

from recflow.artifacts import file_sha256
from recflow.settings import ROOT
SOURCE = ROOT / "runs/partitions"
BUCKETS = (65536, 262144, 65536, 1024)
KEYS = ("user_id", "video_id", "author_id", "category_level_one")
CONTINUOUS = 12  # duration value/known flag plus five pairs of rate and evidence count


def require(condition, message):
    if not condition:
        raise ValueError(message)


def encode(values, buckets, include_zero=False):
    """固定哈希映射，0 给未知。不同实际 ID 可能映射到同一桶。"""
    x = values.astype(np.uint64)
    x ^= x >> np.uint64(33)
    x *= np.uint64(0xff51afd7ed558ccd)
    x ^= x >> np.uint64(33)
    return np.where(values >= (0 if include_zero else 1), 1 + (x & np.uint64(buckets - 1)), 0).astype(np.int32)


def to_input(c):
    return np.column_stack([encode(c[key].to_numpy(), width, include_zero=key in ("user_id", "video_id"))
                            for key, width in zip(KEYS, BUCKETS)])


def descriptors(ids):
    u, v, a, c = ids.T
    return u, v, a, c, encode(u.astype(np.int64) * 1025 + c, 262144)


class PastRates:
    """更新仅可使用已满足日级反馈延迟且处于拟合阶段的日志。"""

    def __init__(self):
        self.size = (*BUCKETS, 262144)
        self.count = [np.zeros(n + 1, dtype=np.int64) for n in self.size]
        self.positive = [np.zeros_like(c) for c in self.count]
        self.n = self.y = 0

    def daily(self, ids, y):
        keys = descriptors(ids)
        return [(np.bincount(key, minlength=n + 1), np.bincount(key[y == 1], minlength=n + 1))
                for key, n in zip(keys, self.size)], len(y), int(y.sum())

    def add(self, daily):
        pairs, n, y = daily
        for i, (count, positive) in enumerate(pairs):
            self.count[i] += count
            self.positive[i] += positive
        self.n += n
        self.y += y

    def features(self, ids, duration):
        prior = (self.y + 1) / (self.n + 2)
        features = [np.log1p(np.maximum(duration, 0) / 1000) / 5, duration > 0]
        for key, counts, hits in zip(descriptors(ids), self.count, self.positive):
            n = np.where(key != 0, counts[key], 0)
            p = np.where(key != 0, hits[key], 0)
            features.extend(((p + 30 * prior) / (n + 30), np.log1p(n) / 10))
        return np.stack(features, axis=1).astype(np.float32)


def histories(history, keys):
    """索引 0 对应空历史。每条记录依次存视频、类别、反馈，最近在前。"""
    u = history["user_id"].to_numpy()
    users, start, size = np.unique(u, return_index=True, return_counts=True)
    arr = np.zeros((len(users) + 1, 20, 3), dtype=np.int32)
    r = np.repeat(np.arange(1, len(users) + 1), size)
    position = np.repeat(start + size - 1, size) - np.arange(len(u))
    arr[r, position, 0] = encode(history["video_id"].to_numpy(), BUCKETS[1], include_zero=True)
    arr[r, position, 1] = encode(history["category_level_one"].to_numpy(), BUCKETS[3])
    arr[r, position, 2] = history["long_view"].to_numpy() + 1
    used = np.zeros(len(keys), dtype=np.int32)
    if len(users):
        where = np.searchsorted(users, keys)
        safe = np.minimum(where, len(users) - 1)
        used = np.where((where < len(users)) & (users[safe] == keys), where + 1, 0).astype(np.int32)
    return arr, used


def days_for(manifest, protocol):
    roles = {"train": "fit_parameters", "calibration": "fit_calibrator", "validation": "select_policy"}
    for day, item in sorted(manifest["days"].items()):
        role = item["partition"]
        require(role in roles and day < manifest["schedule_inclusive"]["test"][0], "Non-development entry")
        if day <= protocol["selection_label_cutoffs_inclusive"][roles[role]]:
            yield day, role


def sample_requests(groups, fraction):
    if fraction == 1:
        return np.ones(len(groups), dtype=bool)
    width = 2 ** 20
    return encode(groups, width, include_zero=True) <= int(width * fraction)


def prepare(out, fraction):
    from recflow.data.partitions import load_day

    manifest_file = SOURCE / "split_manifest.json"
    protocol_file = ROOT / "configs/protocol.json"
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    protocol = json.loads(protocol_file.read_text(encoding="utf-8"))
    out.mkdir(parents=True, exist_ok=False)
    records = {"paths": {}, "split_sha256": file_sha256(manifest_file), "protocol_sha256": file_sha256(protocol_file),
               "data_code_sha256": file_sha256(Path(__file__)), "training_request_fraction": fraction,
               "table_sizes": BUCKETS, "selection_hash": "encode(request_id, 2**20)", "smoothing": 30}
    rates = PastRates()
    pending = []
    limit = date.fromisoformat(protocol["selection_label_cutoffs_inclusive"]["fit_parameters"])
    for day, role in days_for(manifest, protocol):
        batch = load_day(SOURCE, manifest, day)
        c, labels = batch["candidates"], batch["feedback"]
        y = labels["long_view"].to_numpy()
        day_date = date.fromisoformat(day)
        eligible = min(day_date - timedelta(days=2), limit)
        while pending and pending[0][0] <= eligible:
            rates.add(pending.pop(0)[1])
        ids = to_input(c)
        groups = c["request_id"].to_numpy()
        keep = sample_requests(groups, fraction) if role == "train" else np.ones(len(groups), dtype=bool)
        if role == "train":
            pending.append((day_date, rates.daily(ids, y)))
        duration = c["duration"].to_numpy()[keep]
        user = c["user_id"].to_numpy()[keep]
        h, lookup = histories(batch["history"], user)
        f = rates.features(ids[keep], duration)
        path = out / f"{day}.npz"
        np.savez(path, ids=ids[keep], dense=f, history=h, lookup=lookup, labels=y[keep],
                 user=user, request=groups[keep], candidate_index=c["candidate_index"].to_numpy()[keep],
                 length=c["candidate_count"].to_numpy()[keep])
        records["paths"][day] = {"file": path.name, "sha256": file_sha256(path),
                                 "role": role, "rows": len(user), "requests": len(np.unique(groups[keep])),
                                 "statistics_available_through": eligible.isoformat(),
                                 "statistics_exposures": rates.n, "cold_history_rows": int((lookup == 0).sum())}
        print(day, role, len(user), rates.n, flush=True)
    with (out / "data_manifest.json").open("x", encoding="utf-8") as f:
        json.dump(records, f, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--fraction", type=float, required=True)
    args = parser.parse_args()
    require(0 < args.fraction <= 1, "Fraction must be in (0, 1]")
    prepare(args.out, args.fraction)
