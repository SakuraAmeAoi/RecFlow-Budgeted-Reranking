"""审计已校验的 RecFlow realshow 归档，使用按日向量运算。"""

import argparse
from collections import Counter
from datetime import date, timedelta
from pathlib import Path, PurePosixPath
import json
import shutil
import tarfile
from time import perf_counter

import numpy as np
import pyarrow as pa
import pyarrow.feather as feather

from recflow.artifacts import file_sha256

ARCHIVE_HASH = "dcdabb81bcb62ab91123582baf53d19c19f4b533434e2ce4f8ca9edab488d276"
SOURCE = "https://huggingface.co/datasets/qi6776/Recflow/blob/main/recflow/realshow.tar.gz"
FIRST = date(2024, 1, 13)
LAST = date(2024, 2, 18)
KEYS = ("request_id", "request_timestamp", "user_id", "video_id")
COLUMNS = (*KEYS, "realshow", "long_view", "duration", "playing_time", "category_level_one", "author_id")


def unpack(archive, output, days):
    """只展开指定日期的 Feather。归档路径、软链接和其他文件类型不参与解包。"""
    if file_sha256(archive) != ARCHIVE_HASH:
        raise ValueError("Archive does not match the publisher's SHA256")
    output.mkdir(parents=True, exist_ok=False)
    seen = set()
    with tarfile.open(archive, "r|gz") as source:
        for item in source:
            name = PurePosixPath(item.name).name
            if name not in days:
                continue
            if not item.isfile() or name in seen:
                raise ValueError(f"Unexpected archive member: {item.name}")
            with source.extractfile(item) as src, (output / name).open("xb") as dst:
                shutil.copyfileobj(src, dst, length=1024 * 1024)
            seen.add(name)
    if seen != days:
        raise ValueError(f"Archive members missing: {sorted(days - seen)}")


def start_mask(fields):
    mask = np.ones(len(fields[0]), dtype=bool)
    mask[1:] = False
    for field in fields:
        mask[1:] |= field[1:] != field[:-1]
    return mask


def numeric(column, dtype, default):
    return column.cast(pa.from_numpy_dtype(dtype)).fill_null(default).to_numpy()


def ids(column):
    if column.null_count or not pa.types.is_integer(column.type):
        raise ValueError(f"Expected complete integer IDs, found {column.type}, nulls={column.null_count}")
    return column.to_numpy()


def summarize_day(table, k):
    req, time, user, video = [ids(table[c]) for c in KEYS]
    shown = numeric(table["realshow"], np.float64, -1)
    if not len(req) or np.any(shown != 1):
        raise ValueError("Expected nonempty realshow-only rows")
    label = numeric(table["long_view"], np.float64, np.nan)
    yes, no = label == 1, label == 0
    missing, invalid = np.isnan(label), ~np.isnan(label) & ~(yes | no)
    play, duration = [numeric(table[name], np.float64, np.nan)
                      for name in ("playing_time", "duration")]
    check = np.isfinite(play) & np.isfinite(duration) & (duration > 0) & (play >= 0) & (yes | no)
    predicted = play >= duration
    category, author = [numeric(table[name], np.float64, np.nan)
                        for name in ("category_level_one", "author_id")]
    first = np.lexsort((video, user, time, req))
    pair_start = start_mask([values[first] for values in (req, time, user, video)])
    starts = np.flatnonzero(pair_start)
    take = first[starts]
    p, n, bad = [np.logical_or.reduceat(value[first], starts) for value in (yes, no, missing | invalid)]
    positive = p & ~n & ~bad
    negative = n & ~p & ~bad
    usable = positive | negative
    breaks = np.flatnonzero(start_mask([values[take] for values in (req, time, user)]))
    number = np.diff(np.r_[breaks, len(take)])
    pos, neg = [np.add.reduceat(v.astype(np.int64), breaks) for v in (positive, negative)]
    anchors = take[breaks]
    mask = number > k
    complete = mask & (pos + neg == number)
    typical = complete & (number <= 6)
    distinct_request_ids = req[anchors]
    reused = int((np.unique(distinct_request_ids, return_counts=True)[1] > 1).sum())
    tag = dict(zip(*[v.tolist() for v in np.unique(number, return_counts=True)]))
    scopes = {
        "all": np.ones(len(anchors), dtype=bool),
        "at_least_k": number >= k,
        "more_than_k": mask,
        "eligible": complete,
        "eligible_with_positive": complete & (pos > 0),
        "eligible_with_both": complete & (pos > 0) & (neg > 0),
        "eligible_4_to_6_for_k3": typical,
        "eligible_typical_with_positive": typical & (pos > 0),
        "eligible_typical_with_both": typical & (pos > 0) & (neg > 0),
        "more_than_six": number > 6,
    }
    rows_per_pair = np.diff(np.r_[starts, len(req)])
    counts = {
        "rows": len(req),
        "unique_request_video": len(take),
        "duplicate_extra_rows": len(req) - len(take),
        "request_video_pairs_with_duplicate_rows": int((rows_per_pair > 1).sum()),
        "requests_with_duplicate_video": int(np.logical_or.reduceat(rows_per_pair > 1, breaks).sum()),
        "duplicate_pairs_with_conflicting_feedback": int((p & n).sum()),
        "request_video_pairs_with_unusable_label": int((~usable).sum()),
        "long_view_missing_rows": int(missing.sum()),
        "long_view_invalid_rows": int(invalid.sum()),
        "long_view_positive_rows": int(yes.sum()),
        "long_view_negative_rows": int(no.sum()),
        "duration_check_rows": int(check.sum()),
        "label_1_lt_duration": int((check & yes & ~predicted).sum()),
        "label_0_ge_duration": int((check & no & predicted).sum()),
        "label_1_eq_duration": int((check & yes & (play == duration)).sum()),
        "label_0_eq_duration": int((check & no & (play == duration)).sum()),
        "category_null_or_nonpositive_rows": int((~np.isfinite(category) | (category <= 0)).sum()),
        "author_null_or_nonpositive_rows": int((~np.isfinite(author) | (author <= 0)).sum()),
    }
    unique_users = {name: np.unique(user[anchors][scope]) for name, scope in scopes.items()}
    num_requests = {name: int(scope.sum()) for name, scope in scopes.items()}
    return counts, tag, unique_users, num_requests, distinct_request_ids, reused, (int(time.min()), int(time.max()))


def coverage(requests, users):
    return {name: {"requests": n, "users": len(users[name]),
                   "request_fraction": n / requests["all"],
                   "user_fraction": len(users[name]) / len(users["all"])}
            for name, n in requests.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True, help="开发日 Feather 文件的目录")
    parser.add_argument("--extract", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--last-development-day", type=date.fromisoformat, default=LAST - timedelta(days=1))
    args = parser.parse_args()
    if not FIRST <= args.last_development_day < LAST:
        parser.error("Choose a development cutoff before February 18")
    if args.out.exists():
        raise FileExistsError(args.out)
    names = {f"{FIRST + timedelta(days=i)}.feather"
             for i in range((args.last_development_day - FIRST).days + 1)}
    if args.extract:
        unpack(args.archive, args.input, names)
    elif file_sha256(args.archive) != ARCHIVE_HASH:
        raise ValueError("Archive hash mismatch")
    start = perf_counter()
    report = {"source": SOURCE, "archive_sha256": ARCHIVE_HASH, "audit_script_sha256": file_sha256(Path(__file__)),
              "k": 3, "key": [*KEYS[:3]], "holdout_day": LAST.isoformat(), "days": {}}
    totals, lengths, all_requests, all_users = Counter(), Counter(), Counter(), {}
    request_ids = []
    daily_reused = 0
    for name in sorted(names):
        path = args.input / name
        table = feather.read_table(path, columns=COLUMNS, memory_map=True)
        counts, histogram, users, requests, ids_for_day, reused, time_range = summarize_day(table, 3)
        day_coverage = coverage(requests, users)
        report["days"][path.stem] = {"sha256": file_sha256(path), "bytes": path.stat().st_size,
                                    "request_timestamp_min_max": time_range, "counters": counts,
                                    "histogram": histogram, "coverage": day_coverage,
                                    "reused_raw_id_within_file": reused}
        totals.update(counts)
        lengths.update(histogram)
        all_requests.update(requests)
        for key, value in users.items():
            all_users[key] = np.union1d(all_users[key], value) if key in all_users else value
        request_ids.append(np.unique(ids_for_day))
        daily_reused += reused
        print(path.stem, counts["rows"], requests["all"], requests["eligible"], flush=True)
    overlap = np.unique(np.concatenate(request_ids), return_counts=True)[1]
    report.update(counters=dict(totals), histogram=dict(sorted(lengths.items())),
                  coverage=coverage(all_requests, all_users),
                  daily_reused_raw_id_total=daily_reused,
                  raw_id_seen_in_multiple_development_files=int((overlap > 1).sum()),
                  audit_seconds=perf_counter() - start)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8", newline="\n") as dst:
        json.dump(report, dst, ensure_ascii=False, indent=2, allow_nan=False)
        dst.write("\n")


if __name__ == "__main__":
    main()
