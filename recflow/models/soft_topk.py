"""Differentiable Top-k with a local, per-request diversity matrix."""

import numpy as np
import torch
from torchsort import soft_rank


class SoftTopK:
    """DDRO ascending soft ranks and smooth selection weights."""

    def __init__(self, k, strength, device):
        self.k = k
        self.strength = strength

    def soft_weights(self, scores):
        if not torch.isfinite(scores).all():
            raise ValueError("Soft ranks require finite scores")
        cutoff = scores.shape[1] - min(self.k, scores.shape[1])
        return torch.sigmoid(soft_rank(scores, regularization_strength=self.strength) - cutoff)

    def retain_top_x(self, scores):
        order = torch.argsort(scores, dim=1, descending=True, stable=True)
        hard = torch.zeros_like(scores)
        return hard.scatter_(1, order[:, :self.k], 1)


def candidate_distances(tags, authors, category_weight, unknown_similarity):
    """类目 Jaccard 和同作者相似度沿用基线模型，对角距离清零。"""
    present = tags >= 0
    totals = present.sum(axis=2)
    intersections = ((tags[:, :, None, :, None] == tags[:, None, :, None, :])
                     & present[:, :, None, :, None]).sum(axis=(-1, -2), dtype=np.float32)
    union = totals[:, :, None] + totals[:, None, :] - intersections
    known = (totals[:, :, None] > 0) & (totals[:, None, :] > 0)
    category = np.full(intersections.shape, unknown_similarity, dtype=np.float32)
    np.divide(intersections, union, out=category, where=known)
    author = np.where((authors[:, :, None] >= 0) & (authors[:, None, :] >= 0),
                      authors[:, :, None] == authors[:, None, :], unknown_similarity).astype(np.float32)
    result = 1 - category_weight * category - (1 - category_weight) * author
    diagonal = np.arange(tags.shape[1])
    result[:, diagonal, diagonal] = 0
    return result


def pair_reward(weights, distances):
    """原作者 q^T D q / ((Σq)^2 - Σq² + eps)，扩展到每组各自的 D。"""
    numerator = (torch.bmm(distances, weights.unsqueeze(-1)).squeeze(-1) * weights).sum(dim=1)
    mass = weights.sum(dim=1).square() - weights.square().sum(dim=1)
    return torch.where(mass > 0, numerator / (mass + 1e-8), torch.zeros_like(mass))


def check_pair_logic(device):
    """检查批量与逐组计算、梯度和手算硬距离。"""
    tags = np.array([[[1, -2], [1, 3], [2, -2]], [[2, -2], [-1, -2], [1, -2]]])
    authors = np.array([[4, 4, 5], [9, 8, -1]])
    d = candidate_distances(tags, authors, 0.5, 0.5)
    expected = np.array([[[0, .25, 1], [.25, 0, 1], [1, 1, 0]],
                         [[0, .75, .75], [.75, 0, .5], [.75, .5, 0]]], dtype=np.float32)
    np.testing.assert_allclose(d, expected)
    distances = torch.from_numpy(d).to(device)
    scores = torch.tensor([[.01, .02, .03], [.04, .03, .02]], device=device, requires_grad=True)
    objective = SoftTopK(2, .05, device)
    batched = pair_reward(objective.soft_weights(scores), distances)
    individual = [pair_reward(objective.soft_weights(scores[i:i + 1]), distances[i:i + 1])
                  for i in range(len(d))]
    reference = torch.cat(individual)
    torch.testing.assert_close(batched, reference, rtol=1e-5, atol=1e-6)
    derivative = torch.autograd.grad(batched.mean(), scores, retain_graph=True)[0]
    baseline = torch.autograd.grad(reference.mean(), scores)[0]
    torch.testing.assert_close(derivative, baseline, rtol=2e-5, atol=2e-6)
    hard = pair_reward(objective.retain_top_x(scores).float(), distances)
    torch.testing.assert_close(hard, torch.tensor([1., .75], device=device))
    assert torch.isfinite(derivative).all() and derivative.abs().sum() > 0
    return {"batched_soft_matches_per_request": True, "batched_gradient_matches_per_request": True,
            "hard_matches_hand_calculation": True, "gradient_l2": float(derivative.norm())}
