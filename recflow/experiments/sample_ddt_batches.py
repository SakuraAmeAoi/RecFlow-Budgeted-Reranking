"""保存 BCE 与可微 Top-3 共用的训练请求批次及真实属性。"""

import argparse
from pathlib import Path
import json

import numpy as np

from recflow.artifacts import file_sha256
from recflow.features.encoding import SOURCE, require
from recflow.data.partitions import load_day


def plan(cache, out):
    manifest_path = SOURCE / "split_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    meta = json.loads((cache / "data_manifest.json").read_text(encoding="utf-8"))
    require(meta["split_sha256"] == file_sha256(manifest_path), "Frozen split mismatch")
    rng = np.random.default_rng(42)
    steps = []
    for day, item in meta["paths"].items():
        if not "2024-01-25" <= day <= "2024-02-03":
            continue
        require(item["role"] == "train" and file_sha256(cache / item["file"]) == item["sha256"], "Invalid training cache")
        c = load_day(SOURCE, manifest, day, ("candidates",))["candidates"]
        with np.load(cache / item["file"], allow_pickle=False) as f:
            request, size, ix = f["request"], f["length"], f["candidate_index"]
        starts = np.r_[0, 1 + np.flatnonzero(request[1:] != request[:-1])]
        for width in (4, 5, 6):
            selected = rng.choice(starts[size[starts] == width], size=(4, 128), replace=False)
            for start in selected:
                rows = start[:, None] + np.arange(width)
                steps.append((day, rows, c["category_level_one"].to_numpy()[ix[rows]], c["author_id"].to_numpy()[ix[rows]]))
    require(len(steps) == 120, "DDT plan must contain 120 fixed batches")
    order = rng.permutation(len(steps))
    contents = {"days": np.asarray([steps[i][0] for i in order]), "cache_sha256": np.asarray(file_sha256(cache / "data_manifest.json"))}
    for step, i in enumerate(order):
        for key, value in zip(("row", "cat", "author"), steps[i][1:]):
            contents[f"{key}_{step}"] = value
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("xb") as f:
        np.savez_compressed(f, **contents)
    print("fixed group batches:", len(steps))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    plan(args.cache, args.out)
