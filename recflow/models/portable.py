"""导出可移植 DeepFM 权重，并核对 NumPy 和 PyTorch 推理。"""

import argparse
import json
from pathlib import Path

import numpy as np
from recflow.artifacts import file_sha256
from recflow.features.encoding import ROOT, require

CACHE = ROOT / "runs/features"
BASELINE = ROOT / "runs/rankers/deepfm_42"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def export_weights(out):
    import torch

    record = read(BASELINE / "report.json")
    source = BASELINE / "ranker.pt"
    require(file_sha256(source) == record["checkpoint_sha256"], "Wrong DeepFM checkpoint")
    state = torch.load(source, map_location="cpu", weights_only=True)
    out.mkdir(parents=True, exist_ok=False)
    file = out / "weights.npz"
    with file.open("xb") as f:
        np.savez(f, **{key: value.numpy() for key, value in state.items()})
    with (out / "manifest.json").open("x", encoding="utf-8") as f:
        json.dump({"checkpoint_sha256": record["checkpoint_sha256"], "weights_sha256": file_sha256(file)}, f, indent=2)


def score(ids, dense, h, w):
    """重放现有 DeepFM 的推理层。编码后的历史含 20 项及反馈掩码。"""
    def linear(x, name):
        return x @ w[f"{name}.weight"].T + w[f"{name}.bias"]
    e = np.stack([w[f"fields.{i}.weight"][ids[:, i]] for i in range(4)], axis=1)
    h_values = (w["fields.1.weight"][h[:, 0]] + w["fields.3.weight"][h[:, 1]] +
                w["feedback.weight"][h[:, 2]] + w["lag.weight"])
    valid = h[:, 2] > 0
    pooled = (h_values * valid[:, None]).sum(0) / max(valid.sum(), 1)
    text = np.column_stack((e.reshape(len(e), -1), dense, np.broadcast_to(pooled, (len(e), len(pooled)))))
    hidden = np.maximum(linear(text, "deep.0"), 0)
    hidden = np.maximum(linear(hidden, "deep.2"), 0)
    fm = .5 * ((e.sum(1) ** 2 - (e ** 2).sum(1)).sum(1))
    wide = sum(w[f"first.{i}.weight"][ids[:, i], 0] for i in range(4))
    return linear(hidden, "deep.4")[:, 0] + linear(dense, "linear")[:, 0] + wide + fm


def verify_cpu(weights, out):
    """以同一检查点的 PyTorch CPU 实现验证可移植打分。"""
    import torch
    from recflow.models.rankers import Ranker

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    model = Ranker("deepfm").eval()
    model.load_state_dict(torch.load(BASELINE / "ranker.pt", map_location="cpu", weights_only=True))
    worst = 0.
    path = CACHE / "2024-02-10.npz"
    with np.load(path, allow_pickle=False) as a, np.load(weights / "weights.npz", allow_pickle=False) as w:
        groups = a["request"]
        starts = np.r_[0, np.flatnonzero(groups[1:] != groups[:-1]) + 1]
        selected = set(map(int, np.random.default_rng(42).choice(groups[starts], 64, replace=False))) | {855, 123, 4060, 121, 805}
        ids, dense, history, lookup = (a[k] for k in ("ids", "dense", "history", "lookup"))
        with torch.inference_mode():
            for request in selected:
                i = np.flatnonzero(groups == request)
                z = model(torch.from_numpy(ids[i]), torch.from_numpy(dense[i]), torch.from_numpy(history[lookup[i]])).numpy()
                test = score(ids[i], dense[i], history[lookup[i[0]]], w)
                require(np.allclose(test, z, atol=4e-6, rtol=1e-6), "Portable CPU scorer differs from PyTorch CPU")
                worst = max(worst, float(np.abs(z - test).max()))
    with out.open("x", encoding="utf-8") as f:
        json.dump({"requests": len(selected), "max_deviation": worst, "pass": True}, f, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("export", "verify"))
    parser.add_argument("--weights", type=Path, default=ROOT / "runs/portable_deepfm")
    args = parser.parse_args()
    if args.mode == "export":
        export_weights(args.weights)
    else:
        verify_cpu(args.weights, args.weights / "cpu_parity.json")
