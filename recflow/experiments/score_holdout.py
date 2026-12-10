"""在 GPU 上给冻结的候选打分。入口只加载特征和权重。"""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from recflow.experiments.freeze import authorized, read, ref, verify_lock, write
from recflow.features.encoding import require
from recflow.models.rankers import Ranker
from recflow.experiments.train_ranker import forward


@torch.inference_mode()
def score(lock_file, manifest_file, out, batch):
    begin = perf_counter()
    require(torch.cuda.is_available() and batch > 0, "A working CUDA device and positive batch are required")
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    frozen = verify_lock(lock_file)
    cache = read(manifest_file)
    require(cache["freeze"] == ref(lock_file) and list(cache["days"]) == frozen["test_days"], "Wrong feature cache")
    out.mkdir(parents=True, exist_ok=False)
    models = {}
    for seed, arms in frozen["models"].items():
        for arm in ("original", "continued_bce", "ddt"):
            model = Ranker("deepfm").cuda()
            model.load_state_dict(torch.load(authorized(arms[arm]["weights"]), weights_only=True, map_location="cpu"))
            models[seed, arm] = model.eval()
    torch.cuda.reset_peak_memory_stats()
    days = {}
    for day, day_data in cache["days"].items():
        start = perf_counter()
        with np.load(authorized(day_data["feature"]), allow_pickle=False) as features:
            ix = features["candidate_index"]
            x = {key: torch.as_tensor(features[key], device="cuda") for key in ("ids", "dense", "history", "lookup")}
        predictions = {"candidate_index": ix}
        for (seed, arm), model in models.items():
            z = torch.cat([forward(model, x, slice(i, i + batch)) for i in range(0, len(ix), batch)]).cpu().numpy()
            require(np.isfinite(z).all() and z.shape == ix.shape, "Non-finite or unaligned logits")
            predictions[f"{seed}_{arm}"] = z
        file = out / f"{day}.npz"
        np.savez(file, **predictions)
        days[day] = {"logits": ref(file), "rows": len(ix), "seconds": perf_counter() - start}
        del x
        print(day, len(ix), round(days[day]["seconds"], 2), flush=True)
    write(out / "manifest.json", {"freeze": ref(lock_file), "cache": ref(manifest_file), "days": days, "batch": batch,
                                  "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
                                  "peak_cuda_mib": torch.cuda.max_memory_allocated() / 2**20,
                                  "seconds": perf_counter() - begin})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=8192)
    args = parser.parse_args()
    score(args.freeze.resolve(), args.cache.resolve(), args.out.resolve(), args.batch)
