"""只用请求前特征决定是否换片。用于训练、离线重放及单请求演示。"""

from dataclasses import dataclass
from itertools import product

import numpy as np

from recflow.evaluation.metrics import WEIGHTS, distinct_known


FEATURE_NAMES = (
    "slot_weight", "original_probability", "replacement_probability", "probability_difference",
    "utility_loss", "known_candidate_count", "known_history_size", "history_positive_count",
    "history_out_positive_category", "history_in_positive_category", "history_out_negative_category",
    "history_in_negative_category", "original_category_known", "replacement_category_known",
    "same_category_as_other_picks_out", "same_category_as_other_picks_in", "category_coverage_change",
    "same_author_as_other_picks_out", "same_author_as_other_picks_in",
    "replacement_duration_scaled", "original_duration_scaled", "original_user_category_rate",
    "replacement_user_category_rate", "replacement_category_rate", "original_category_rate",
    "overlap_watch_probability_out", "overlap_watch_probability_in", "same_video_in_history_out",
    "same_video_in_history_in",
)


@dataclass
class Actions:
    base: np.ndarray
    slot: np.ndarray
    outgoing: np.ndarray
    incoming: np.ndarray
    loss: np.ndarray
    features: np.ndarray
    feasible: np.ndarray


def enumerate_actions(logits, p, category, author, dense, encoded, histories, cap=.015):
    """每组 4～6 条按冻结视频 ID 顺序传入。标签不在接口中。"""
    n, m = p.shape
    if m not in (4, 5, 6) or logits.shape != p.shape or not np.isfinite(logits).all():
        raise ValueError("Expected finite, aligned scores for 4–6 items")
    if not (np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()):
        raise ValueError("Invalid probability")
    idx = np.arange(n)
    rank = np.argsort(-logits, axis=1, kind="stable")
    base = rank[:, :3]
    reference = p[idx[:, None], base] @ WEIGHTS
    if np.any(np.diff(p[idx[:, None], rank], axis=1) > 1e-12):
        raise ValueError("Calibrated probabilities must preserve score order")
    cols, costs, outs, ins, slots = [], [], [], [], []
    history_valid = histories[..., 2] > 0
    hpos = histories[..., 2] == 2
    hneg = histories[..., 2] == 1
    for slot, rank_in in product((1, 2), range(3, m)):
        out, inc = rank[:, slot], rank[:, rank_in]
        kept = base[:, np.arange(3) != slot]
        p_out, p_in = p[idx, out], p[idx, inc]
        cost = np.maximum((p_out - p_in) * WEIGHTS[slot], 0)
        loss = np.divide(cost, reference, out=np.zeros(n), where=reference > 0)
        c_out, c_in = category[idx, out], category[idx, inc]
        other_c = category[idx[:, None], kept]
        same_out = (c_out[:, None] == other_c) & (c_out[:, None] > 0)
        same_in = (c_in[:, None] == other_c) & (c_in[:, None] > 0)
        change = ((c_in > 0) & ~same_in.any(1)).astype(int) - ((c_out > 0) & ~same_out.any(1))
        a_out, a_in = author[idx, out], author[idx, inc]
        other_a = author[idx[:, None], kept]
        author_out = ((a_out[:, None] == other_a) & (a_out[:, None] > 0)).sum(1)
        author_in = ((a_in[:, None] == other_a) & (a_in[:, None] > 0)).sum(1)
        out_cat, in_cat = encoded[idx, out, 3], encoded[idx, inc, 3]
        matched_out = (histories[..., 1] == out_cat[:, None]) & (out_cat[:, None] > 0)
        matched_in = (histories[..., 1] == in_cat[:, None]) & (in_cat[:, None] > 0)
        other_p = p[idx[:, None], kept]
        change_features = (
            np.full(n, WEIGHTS[slot]), p_out, p_in, p_in - p_out, loss, np.full(n, m),
            history_valid.sum(1), hpos.sum(1), (matched_out & hpos).sum(1), (matched_in & hpos).sum(1),
            (matched_out & hneg).sum(1), (matched_in & hneg).sum(1), c_out > 0, c_in > 0,
            same_out.sum(1), same_in.sum(1), change, author_out, author_in,
            dense[idx, inc, 0], dense[idx, out, 0], dense[idx, out, 10], dense[idx, inc, 10],
            dense[idx, inc, 8], dense[idx, out, 8],
            1 - np.prod(1 - same_out * other_p, axis=1), 1 - np.prod(1 - same_in * other_p, axis=1),
            ((histories[..., 0] == encoded[idx, out, 1][:, None]) & history_valid).any(1),
            ((histories[..., 0] == encoded[idx, inc, 1][:, None]) & history_valid).any(1),
        )
        cols.append(np.stack(change_features, axis=1).astype(np.float32))
        costs.append(loss)
        outs.append(out)
        ins.append(inc)
        slots.append(slot)
    losses = np.column_stack(costs)
    return Actions(base, np.asarray(slots), np.column_stack(outs), np.column_stack(ins), losses,
                   np.stack(cols, axis=1), losses <= cap + 1e-12)


def outcomes(actions, y, category):
    """标签从独立入口进入，用于训练或评价。线上决策完全跳过此函数。"""
    ix = np.arange(len(y))
    y0 = y[ix[:, None], actions.base]
    base_c = distinct_known(np.where(y0, category[ix[:, None], actions.base], 0))
    c, relevance = [], []
    for a, slot in enumerate(actions.slot):
        order = actions.base.copy()
        order[:, slot] = actions.incoming[:, a]
        after_y = y[ix[:, None], order]
        c.append(distinct_known(np.where(after_y, category[ix[:, None], order], 0)) - base_c)
        relevance.append(after_y[:, slot] - y0[:, slot])
    dc = np.column_stack(c)
    dr = np.column_stack(relevance)
    if ((dc > 0) & (dr < 0)).any() or ((dc < 0) & (dr > 0)).any():
        raise ValueError("Impossible category and relevance outcome")
    ideal = (np.arange(3) < y.sum(1, keepdims=True)) @ WEIGHTS
    delta_ndcg = np.divide(dr * WEIGHTS[actions.slot], ideal[:, None],
                          out=np.zeros_like(dr, dtype=float), where=ideal[:, None] > 0)
    baseline = np.divide(y0 @ WEIGHTS, ideal, out=np.full(len(y), np.nan), where=ideal > 0)
    return dc, dr, delta_ndcg, baseline


def estimate(actions, model):
    n, m = actions.feasible.shape
    shape = (n, m, 3)
    pc, pr = np.zeros(shape), np.zeros(shape)
    pc[..., 1] = pr[..., 1] = 1
    allowed = actions.feasible
    if allowed.any():
        x = actions.features[allowed]
        for table, name in ((pc, "category"), (pr, "relevance")):
            fitted = model[name]
            if not np.array_equal(fitted.classes_, [-1, 0, 1]):
                raise ValueError("Expected loss, tie, and gain classes")
            table[allowed] = fitted.predict_proba(x)
    # 未知类别在评测中不计数。将不可能的增益或损失概率转回“无变化”。
    out_unknown = actions.features[..., FEATURE_NAMES.index("original_category_known")] == 0
    in_unknown = actions.features[..., FEATURE_NAMES.index("replacement_category_known")] == 0
    for column, impossible in ((0, out_unknown), (2, in_unknown)):
        pc[..., 1][impossible] += pc[..., column][impossible]
        pc[..., column][impossible] = 0
    return {"category_gain": pc[..., 2] - pc[..., 0], "long_view_gain": pr[..., 2] - pr[..., 0],
            "long_view_risk": pr[..., 0], "probability_category_gain": pc[..., 2]}


def best_action(utility, allowed):
    score = np.where(allowed, utility, -np.inf)
    action = score.argmax(1)
    return np.where(allowed.any(1), action, -1)


def decide(actions, estimates, min_gain, risk_penalty, risk_cap):
    expected, gain, risk = (estimates[k] for k in ("category_gain", "long_view_gain", "long_view_risk"))
    allowed = actions.feasible & (gain >= 0) & (risk <= risk_cap) & (expected > 0)
    utility = expected + .25 * gain - risk_penalty * risk
    return best_action(utility, allowed & (utility >= min_gain))


def simple_novelty(actions):
    x = actions.features
    diversity = x[..., FEATURE_NAMES.index("category_coverage_change")]
    authors = x[..., FEATURE_NAMES.index("same_author_as_other_picks_out")] - x[..., FEATURE_NAMES.index("same_author_as_other_picks_in")]
    gain = diversity + .25 * authors
    return best_action(gain - actions.loss, actions.feasible & (gain > 0))


def resulting_order(actions, decisions):
    order = actions.base.copy()
    change = np.flatnonzero(decisions >= 0)
    chosen = decisions[change]
    if not actions.feasible[change, chosen].all():
        raise ValueError("Attempted swap outside the fixed budget")
    order[change, actions.slot[chosen]] = actions.incoming[change, chosen]
    return order
