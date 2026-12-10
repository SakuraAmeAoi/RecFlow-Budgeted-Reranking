"""同特征的精排模型、受反馈与历史长度控制的兴趣对照。"""

import torch
from torch import nn

from recflow.features.encoding import BUCKETS, CONTINUOUS


MODELS = ("logistic", "mlp", "deepfm", "din", "interest", "interest_equal", "din_no_history")


def mlp(inputs, widths, outputs):
    layers = []
    for width in widths:
        layers.extend((nn.Linear(inputs, width), nn.ReLU()))
        inputs = width
    return nn.Sequential(*layers, nn.Linear(inputs, outputs))


class Ranker(nn.Module):
    def __init__(self, model, dim=16):
        super().__init__()
        if model not in MODELS:
            raise ValueError(f"Unknown model: {model}")
        self.model = model
        self.dim = dim
        self.linear = nn.Linear(CONTINUOUS, 1)
        if model == "logistic":
            return
        self.fields = nn.ModuleList(nn.Embedding(n + 1, dim, padding_idx=0) for n in BUCKETS)
        for table in self.fields:
            nn.init.normal_(table.weight[1:], std=.02)
        self.feedback = nn.Embedding(3, dim, padding_idx=0)
        self.lag = nn.Embedding(20, dim)
        self.is_attention = model in ("din", "interest", "interest_equal", "din_no_history")
        self.deep = mlp(CONTINUOUS + 5 * dim, (96, 48), 1)
        if self.is_attention:
            self.match = mlp(4 * dim, (32, 16), 1)
        if model == "deepfm":
            self.first = nn.ModuleList(nn.Embedding(n + 1, 1, padding_idx=0) for n in BUCKETS)
            for table in self.first:
                nn.init.zeros_(table.weight)
        if model in ("interest", "interest_equal"):
            self.gate = mlp(CONTINUOUS + 2, (16,), 1)

    @staticmethod
    def pool(history, weight, mask):
        w = weight * mask
        return (history * w[..., None]).sum(1) / w.sum(1, keepdim=True).clamp_min(1e-8)

    def forward(self, ids, dense, sequence):
        wide = self.linear(dense)
        if self.model == "logistic":
            return wide[:, 0]
        embed = torch.stack([table(ids[:, i]) for i, table in enumerate(self.fields)], dim=1)
        valid = sequence[..., 2] != 0
        if self.model == "din_no_history":
            valid = torch.zeros_like(valid)
        h = (self.fields[1](sequence[..., 0]) + self.fields[3](sequence[..., 1]) +
             self.feedback(sequence[..., 2]) + self.lag.weight[None])
        if self.is_attention:
            target = (embed[:, 1] + embed[:, 3])[:, None].expand_as(h)
            activation = torch.sigmoid(self.match(torch.cat((target, h, target - h, target * h), dim=-1)).squeeze(-1))
            if self.model in ("interest", "interest_equal"):
                # 近期最多五条，长期使用余下记录。两路共享局部激活参数。
                short = self.pool(h[:, :5], activation[:, :5], valid[:, :5])
                long = self.pool(h[:, 5:], activation[:, 5:], valid[:, 5:])
                count_s = valid[:, :5].sum(1, keepdim=True).float()
                count_l = valid[:, 5:].sum(1, keepdim=True).float()
                if self.model == "interest":
                    gate = torch.sigmoid(self.gate(torch.cat((dense, count_s / 5, count_l / 15), dim=1)))
                    support_s = gate * count_s / (count_s + 4)
                    support_l = (1 - gate) * count_l / (count_l + 4)
                else:
                    support_s = (count_s > 0).float()
                    support_l = (count_l > 0).float()
                summary = (support_s * short + support_l * long) / (support_s + support_l).clamp_min(1e-8)
            else:
                # DIN 局部激活对各事件独立打权，累计强度随证据量变化。
                summary = (h * (activation * valid)[..., None]).sum(1) / 5
        else:
            summary = self.pool(h, torch.ones_like(valid, dtype=h.dtype), valid)
        logits = self.deep(torch.cat((embed.flatten(1), dense, summary), dim=1)) + wide
        if self.model == "deepfm":
            categorical_wide = sum(layer(ids[:, i]) for i, layer in enumerate(self.first))
            fm = .5 * (embed.sum(1).square() - embed.square().sum(1)).sum(1, keepdim=True)
            logits = logits + fm + categorical_wide
        return logits[:, 0]
