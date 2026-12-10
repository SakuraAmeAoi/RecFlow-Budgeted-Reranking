"""Per-user AUC with support for tied scores."""

import numpy as np


def auc_by_group(labels, scores, groups):
    """每组正负例两两比较，得分相同各计半分，仅保留有两类标签的组。"""
    order = np.lexsort((scores, groups))
    group = groups[order]
    score = scores[order]
    label = labels[order].astype(np.int64)
    # 相同用户内，将相同分数的正例和负例合并，再累加分数更低的负例。
    starts = np.r_[0, np.flatnonzero((group[1:] != group[:-1]) | (score[1:] != score[:-1])) + 1]
    positive = np.add.reduceat(label, starts)
    negative = np.diff(np.r_[starts, len(group)]) - positive
    group_at_tie = group[starts]
    group_starts = np.r_[0, np.flatnonzero(np.diff(group_at_tie)) + 1]
    lower = negative.cumsum() - negative
    lower -= np.repeat(lower[group_starts], np.diff(np.r_[group_starts, len(starts)]))
    concordant = np.add.reduceat(positive * (lower + negative / 2), group_starts)
    pairs = np.add.reduceat(positive, group_starts) * np.add.reduceat(negative, group_starts)
    valid = pairs > 0
    return group_at_tie[group_starts][valid], concordant[valid] / pairs[valid]
