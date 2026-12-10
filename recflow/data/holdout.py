"""按冻结协议生成 RecFlow 留出期特征，当前请求的反馈单独保管。"""

import argparse
from datetime import date
from pathlib import Path
import shutil
import tarfile
from time import perf_counter

import numpy as np
import pyarrow as pa
import pyarrow.feather as feather

from recflow.experiments.freeze import (
    ARCHIVE, CACHE, CONFIG, DEV_AUDIT, RAW_DEV, SOURCE, TEST_DAYS,
    read, ref, verify_lock, write,
)
from recflow.data.partitions import COLUMNS, day_events, freeze_day, history_for, load_day, recent
from recflow.features.encoding import PastRates, file_sha256, histories, require, to_input
from recflow.evaluation.oracle import profile


def roll(rolling, pending):
    return pending if rolling is None else recent(pa.concat_tables([rolling, pending]))


def from_development():
    split = read(SOURCE / "split_manifest.json")
    cache = read(CACHE / "data_manifest.json")
    cutoff = read(CONFIG)["selection_label_cutoffs_inclusive"]["fit_parameters"]
    rates = PastRates()
    rolling = pending = None
    parity_day = "2024-02-10"
    parity = []
    for day in sorted(split["days"]):
        batch = load_day(SOURCE, split, day, ("candidates", "feedback"))
        c, feedback = batch["candidates"], batch["feedback"]
        day_date = date.fromisoformat(day)
        if day <= cutoff:
            rates.add(rates.daily(to_input(c), feedback["long_view"].to_numpy()))
        if day == parity_day:
            path = CACHE / cache["paths"][day]["file"]
            require(file_sha256(path) == cache["paths"][day]["sha256"], "Development cache changed")
            ids = to_input(c)
            h, lookup = histories(history_for(rolling, np.unique(c["user_id"].to_numpy()), day_date),
                                  c["user_id"].to_numpy())
            candidate_features = dict(ids=ids, history=h, lookup=lookup,
                                      dense=rates.features(ids, c["duration"].to_numpy()),
                                      candidate_index=c["candidate_index"].to_numpy())
            with np.load(path, allow_pickle=False) as expected:
                for key, value in candidate_features.items():
                    require(np.array_equal(value, expected[key]), f"Development parity failed for {key}")
                    parity.append(key)
            require(rates.n == cache["paths"][day]["statistics_exposures"], "Rate history changed")
        if pending is not None:
            rolling = roll(rolling, pending)
        pending = day_events(c, feedback, day_date)
    require(parity and max(split["days"]) == "2024-02-11", "Missing development parity or boundary")
    return rolling, pending, rates, {"day": parity_day, "exact_arrays": parity, "rate_exposures": rates.n}


def archive_last_day(audit, out):
    require(file_sha256(ARCHIVE) == audit["archive_sha256"], "Original exposure archive changed")
    raw = out / f"{TEST_DAYS[-1]}.feather"
    count = 0
    with tarfile.open(ARCHIVE, mode="r|gz") as archive:
        for member in archive:
            if Path(member.name).name == raw.name:
                require(member.isfile() and count == 0, "Unexpected final archive member")
                with archive.extractfile(member) as src, raw.open("xb") as dst:
                    shutil.copyfileobj(src, dst, length=2**20)
                count += 1
    require(count == 1, "Missing last date of verified archive")
    return raw


def prepare(lock_file, out):
    begin = perf_counter()
    verify_lock(lock_file)
    rolling, pending, rates, parity = from_development()
    print("Development parity", parity, flush=True)
    out.mkdir(parents=True, exist_ok=False)
    audit = read(DEV_AUDIT)
    days = {}
    for day in TEST_DAYS:
        raw = archive_last_day(audit, out) if day == TEST_DAYS[-1] else RAW_DEV / f"{day}.feather"
        raw_hash = file_sha256(raw)
        if day != TEST_DAYS[-1]:
            require(raw_hash == audit["days"][day]["sha256"], f"Raw file changed: {day}")
        d = date.fromisoformat(day)
        table = feather.read_table(raw, columns=COLUMNS, memory_map=True)
        c, feedback, starts, lengths, duplicates = freeze_day(table, d)
        arrays = {k: c[k].to_numpy() for k in c.column_names}
        u, inv = np.unique(arrays["user_id"], return_inverse=True)
        h = history_for(rolling, u, d)
        count, breadth = profile(h, u)
        history, lookup = histories(h, arrays["user_id"])
        ids = to_input(c)
        require(np.array_equal(np.count_nonzero(history[lookup[starts], :, 2], axis=1), count[inv[starts]]),
                "Effective history count differs from profile")
        feature_file = out / f"{day}_features.npz"
        feedback_file = out / f"{day}_feedback.npz"
        np.savez(feature_file, **arrays, ids=ids, dense=rates.features(ids, arrays["duration"]),
                 history=history, lookup=lookup, history_count=count[inv], history_breadth=breadth[inv])
        np.savez(feedback_file, candidate_index=feedback["candidate_index"].to_numpy(),
                 label=feedback["long_view"].to_numpy())
        days[day] = {"feature": ref(feature_file), "label": ref(feedback_file), "raw_sha256": raw_hash,
                     "rows": len(ids), "requests": len(starts), "duplicates_removed": duplicates,
                     "latest_history_day": date.fromordinal(int(h["source_day"].to_numpy().max())).isoformat(),
                     "eligible_requests": int(np.isin(lengths, (4, 5, 6)).sum())}
        print(day, len(ids), days[day]["eligible_requests"], days[day]["latest_history_day"], flush=True)
        rolling = roll(rolling, pending)
        pending = day_events(c, feedback, d)
    write(out / "manifest.json", {"freeze": ref(lock_file), "parity": parity, "days": days,
                                 "archive_sha256": audit["archive_sha256"], "seconds": perf_counter() - begin})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.freeze.resolve(), args.out.resolve())
