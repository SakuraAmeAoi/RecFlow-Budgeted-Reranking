"""冻结 RecFlow 开发集候选、反馈和带一整日延迟的历史快照。"""

import argparse
from datetime import date, datetime, time, timedelta, timezone
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import pyarrow as pa
import pyarrow.feather as feather
import pyarrow.parquet as pq

from recflow.artifacts import file_sha256
from recflow.data.audit import ARCHIVE_HASH, FIRST, LAST, start_mask


from recflow.settings import ROOT
BEIJING = timezone(timedelta(hours=8))
SCHEDULE = {
    "train": (FIRST, date(2024, 2, 4)),
    "calibration": (date(2024, 2, 5), date(2024, 2, 7)),
    "validation": (date(2024, 2, 8), date(2024, 2, 11)),
    "test": (date(2024, 2, 12), LAST),
}
KEYS = ("request_id", "request_timestamp", "user_id", "video_id")
FEATURES = ("category_level_one", "author_id", "duration")
COLUMNS = (*KEYS, *FEATURES, "long_view", "realshow")
HISTORY_NAMES = ("user_id", "source_day", "request_timestamp", "request_id", "video_id", "category_level_one", "long_view")
HISTORY = 20
EMBARGO_DAYS = 1


def require(condition, message):
    if not condition:
        raise ValueError(message)


def midnight(day):
    return int(datetime.combine(day, time(), BEIJING).timestamp() * 1000)


def freeze_day(table, day):
    """保持稳定顺序。同一请求视频重复时保留源文件第一个位置。"""
    require(all(not table[key].null_count for key in (*KEYS, "realshow", "long_view")), "Null key or label")
    a = {key: table[key].to_numpy() for key in (*KEYS, "realshow", "long_view")}
    n = table.num_rows
    require(n and np.all(a["realshow"] == 1) and np.isin(a["long_view"], (0, 1)).all(), "Bad feedback")
    t = a["request_timestamp"]
    require(((t >= midnight(day)) & (t < midnight(day + timedelta(days=1)))).all(), "Wrong exposure day")
    order = np.lexsort((np.arange(n), *(a[key] for key in reversed(KEYS))))
    boundary = start_mask([a[key][order] for key in KEYS])
    groups = np.flatnonzero(boundary)
    y = a["long_view"][order]
    require(np.array_equal(np.maximum.reduceat(y, groups), np.minimum.reduceat(y, groups)), "Conflicting labels")
    selected = order[groups]
    b = {key: a[key][selected] for key in KEYS}
    starts = np.flatnonzero(start_mask([b[key] for key in KEYS[:3]]))
    require(len(np.unique(b["request_id"][starts])) == len(starts), "Reused request ID")
    sizes = np.diff(np.r_[starts, len(selected)])
    indices = np.arange(len(selected), dtype=np.int32)
    candidate = pa.table({
        **b, "candidate_index": indices,
        "candidate_count": np.repeat(sizes.astype(np.int16), sizes),
        **{c: pa.compute.take(table[c], pa.array(selected)).fill_null(0) for c in FEATURES},
    })
    feedback = pa.table({"candidate_index": indices, "long_view": a["long_view"][selected].astype(np.int8)})
    return candidate, feedback, starts, sizes, n - len(selected)


def recent(events):
    """将同一用户同毫秒的事件按请求和视频 ID 排列，便于复算。"""
    if not events.num_rows:
        return events
    arr = {name: events[name].to_numpy() for name in HISTORY_NAMES}
    order = np.lexsort(tuple(arr[c] for c in ("video_id", "request_id", "request_timestamp", "user_id")))
    u = arr["user_id"][order]
    starts = np.flatnonzero(start_mask([u]))
    ends = np.r_[starts[1:], len(order)]
    latest = np.maximum(starts, ends - HISTORY)
    keep = np.arange(len(order)) >= np.repeat(latest, ends - starts)
    return events.take(pa.array(order[keep]))


def day_events(candidates, labels, day):
    return recent(pa.table({
        key: (np.full(candidates.num_rows, day.toordinal(), dtype=np.int32) if key == "source_day"
              else labels[key] if key == "long_view" else candidates[key])
        for key in HISTORY_NAMES
    }))


def history_for(snapshot, users, day):
    history = snapshot.filter(pa.array(np.isin(snapshot["user_id"].to_numpy(), users)))
    src = history["source_day"].to_numpy()
    t = history["request_timestamp"].to_numpy()
    require((src <= day.toordinal() - EMBARGO_DAYS - 1).all(), "History day leakage")
    if len(src):
        require((t < midnight(day - timedelta(days=EMBARGO_DAYS))).all(), "History timestamp leakage")
        require(np.unique(history["user_id"].to_numpy(), return_counts=True)[1].max() <= HISTORY, "History too long")
    return history


def write_part(table, folder, name):
    path = folder / f"{name}.parquet"
    pq.write_table(table, path, compression="zstd")
    return {"path": f"{folder.name}/{path.name}", "rows": table.num_rows, "sha256": file_sha256(path)}


def build(source, audit_file, output):
    audit = json.loads(audit_file.read_text(encoding="utf-8"))
    require(audit["archive_sha256"] == ARCHIVE_HASH and audit["holdout_day"] == LAST.isoformat(), "Wrong source audit")
    output.mkdir(parents=True, exist_ok=False)
    manifest = {"source_archive_sha256": ARCHIVE_HASH, "source_audit_sha256": file_sha256(audit_file),
                "builder_sha256": file_sha256(Path(__file__)), "python": platform.python_version(),
                "numpy": np.__version__, "pyarrow": pa.__version__, "timezone": "UTC+08:00",
                "schedule_inclusive": {key: [d.isoformat() for d in value] for key, value in SCHEDULE.items()},
                "days": {}, "partitions": {},
                "holdout": {"state": "excluded_from_model_development",
                            "preflight_audit_end": "2024-02-17",
                            "archive_only_member": f"{LAST}.feather"},
                "history": {"limit": HISTORY, "embargo_days": EMBARGO_DAYS, "source_day_encoding": "Python date ordinal",
                            "anchored_at": "target day midnight", "columns": HISTORY_NAMES}}
    rolling = pending = None
    users_by_split = {}
    started = perf_counter()
    for key, (first, last) in SCHEDULE.items():
        if key == "test":
            break
        split_counts = dict(rows=0, requests=0, primary_requests=0, primary_positive_requests=0)
        split_users = {group: set() for group in ("all", "primary", "primary_positive")}
        for step in range((last - first).days + 1):
            day = first + timedelta(days=step)
            name = day.isoformat()
            file = source / f"{day}.feather"
            input_hash = file_sha256(file)
            old = audit["days"][name]
            require(input_hash == old["sha256"], f"Source hash differs: {name}")
            candidates, labels, starts, sizes, duplicates = freeze_day(
                feather.read_table(file, columns=COLUMNS, memory_map=True), day)
            events = day_events(candidates, labels, day)
            if rolling is None:
                rolling = events.slice(0, 0)
            user_ids = candidates["user_id"].to_numpy()[starts]
            current = history_for(rolling, np.unique(user_ids), day)
            primary = (sizes >= 4) & (sizes <= 6)
            pos = np.add.reduceat(labels["long_view"].to_numpy().astype(np.int32), starts) > 0
            require(int(primary.sum()) == old["coverage"]["eligible_4_to_6_for_k3"]["requests"]
                    and int((primary & pos).sum()) == old["coverage"]["eligible_typical_with_positive"]["requests"]
                    and len(starts) == old["coverage"]["all"]["requests"]
                    and candidates.num_rows + duplicates == old["counters"]["rows"], f"Count differs: {name}")
            folder = output / name
            folder.mkdir()
            counts = dict(rows=candidates.num_rows, requests=len(starts), primary_requests=int(primary.sum()),
                          primary_positive_requests=int((primary & pos).sum()))
            for group, values in (("all", user_ids), ("primary", user_ids[primary]),
                                  ("primary_positive", user_ids[primary & pos])):
                split_users[group].update(map(int, np.unique(values)))
            for metric, value in counts.items():
                split_counts[metric] += value
            manifest["days"][name] = {
                "partition": key, "input_sha256": input_hash, **counts, "duplicates_removed": duplicates,
                "history_covered_users": len(np.unique(current["user_id"].to_numpy())),
                "history_rows_checked": current.num_rows,
                "files": {label: write_part(value, folder, label)
                          for label, value in (("candidates", candidates), ("feedback", labels), ("history", current))},
            }
            # 日 D 产出的快照看不到 D 和 D-1，更新后留给 D+1。
            if pending is not None:
                rolling = recent(pa.concat_tables([rolling, pending]))
            pending = events
            print(name, key, counts["requests"], counts["primary_requests"], current.num_rows, flush=True)
        users_by_split[key] = split_users["all"]
        manifest["partitions"][key] = {**split_counts, **{f"users_{g}": len(u) for g, u in split_users.items()}}
    manifest["user_overlap_train_validation"] = len(users_by_split["train"] & users_by_split["validation"])
    manifest["history_rows_checked"] = sum(r["history_rows_checked"] for r in manifest["days"].values())
    manifest["elapsed_seconds"] = perf_counter() - started
    with (output / "split_manifest.json").open("x", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")


def load_day(root, manifest, day, fields=("candidates", "feedback", "history")):
    """共享入口重新核对文件摘要。最后留出日未出现在开发集清单中。"""
    records = manifest["days"][day]["files"]
    result = {}
    for name in fields:
        record = records[name]
        path = root / record["path"]
        require(file_sha256(path) == record["sha256"], f"Protocol artifact changed: {record['path']}")
        result[name] = pq.read_table(path)
        require(result[name].num_rows == record["rows"], "Artifact row count differs")
    if "candidates" in result and "feedback" in result:
        for role in ("candidates", "feedback"):
            expected = np.arange(result[role].num_rows)
            require(np.array_equal(result[role]["candidate_index"].to_numpy(), expected), "Candidate misalignment")
        require(result["candidates"].num_rows == result["feedback"].num_rows, "Feedback length differs")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "data/recflow/development_realshow")
    parser.add_argument("--audit", type=Path, default=ROOT / "runs/exposure_audit/data_audit.json")
    parser.add_argument("--out", type=Path, default=ROOT / "runs/partitions")
    args = parser.parse_args()
    build(args.source, args.audit, args.out)


if __name__ == "__main__":
    main()
