"""在同一原榜的合法单换动作上比较 RecFlow 重排方法。"""

from dataclasses import dataclass
from itertools import product

import numpy as np

from recflow.evaluation.metrics import measure, prediction_loss
from recflow.rerank.swap import FEATURE_NAMES, best_action, estimate, resulting_order


TUNABLE = ("novelty", "mmr", "fixed_budget", "personal_budget", "learned_fixed",
           "learned_dynamic", "no_history", "no_risk", "no_context", "random")
FIXED = ("original", "continued_bce", "ddt")
HISTORY_COLUMNS = (6, 7, 8, 9, 10, 11, 21, 22, 27, 28)
CONTEXT_COLUMNS = (14, 15, 16, 17, 18, 25, 26)
COLUMNS = ("category_gain", "long_view_gain", "ndcg_gain", "changed", "prediction_loss",
           "violation", "long_view_harm", "long_view_help", "hard_ild_gain")


def grid(method, cfg):
    if method in FIXED:
        return [{}]
    values = (cfg["mmr_relevance_weights"] if method == "mmr" else
              cfg["rule_author_weights"] if method in ("novelty", "fixed_budget", "personal_budget") else
              [0, 1, 2] if method == "random" else cfg["learned_settings"])
    return [dict(cap=cap, thin=thin, parameters=params)
            for cap, params, thin in product(cfg["caps"], values, cfg["thinning"])]


def uniform(ids, salt):
    """跨种子共用的确定性抽样，减小匹配换片率时的抽样噪音。"""
    z = np.asarray(ids, np.uint64) + np.uint64(salt)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xbf58476d1ce4e5b9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94d049bb133111eb)
    return ((z ^ (z >> np.uint64(31))) >> np.uint64(11)).astype(float) / 2 ** 53


def similarity(c, q):
    ci, cj = c[:, :, None], c[:, None, :]
    ai, aj = q[:, :, None], q[:, None, :]
    cs = np.where((ci > 0) & (cj > 0), ci == cj, .5)
    ats = np.where((ai > 0) & (aj > 0), ai == aj, .5)
    return cs, ats


def distances(c, a, order):
    cs, ats = similarity(c, a)
    n = len(order)
    tri = ((0, 1), (0, 2), (1, 2))
    sim = .5 * (cs + ats)
    return 1 - sum(sim[np.arange(n), order[:, i], order[:, j]] for i, j in tri) / 3


@dataclass
class Block:
    batch: object
    factor: np.ndarray
    fixed_orders: dict
    predictions: dict

    def __post_init__(self):
        b = self.batch
        a = b.actions
        n = len(b.users)
        row = np.arange(n)
        n_candidates = b.category.shape[1]
        cs, authors = similarity(b.category, b.author)
        self.category_pair = np.empty_like(a.loss)
        self.author_pair = np.empty_like(a.loss)
        self.max_sim = np.empty_like(a.loss)
        self.d_ild = np.empty_like(a.loss)
        for j, slot in enumerate(a.slot):
            keep = a.base[:, np.arange(3) != slot]
            out, inc = a.outgoing[:, j], a.incoming[:, j]
            sides = row[:, None], keep
            ci, co = cs[sides[0], inc[:, None], keep], cs[sides[0], out[:, None], keep]
            ai, ao = authors[sides[0], inc[:, None], keep], authors[sides[0], out[:, None], keep]
            self.category_pair[:, j] = (co - ci).sum(1)
            self.author_pair[:, j] = (ao - ai).sum(1)
            self.max_sim[:, j] = .5 * ((co + ao).max(1) - (ci + ai).max(1))
            self.d_ild[:, j] = .5 * (self.category_pair[:, j] + self.author_pair[:, j]) / 3
        self.plain_cover = a.features[..., FEATURE_NAMES.index("category_coverage_change")]
        self.author_repeat = (a.features[..., FEATURE_NAMES.index("same_author_as_other_picks_out")] -
                              a.features[..., FEATURE_NAMES.index("same_author_as_other_picks_in")])
        self.score_difference = a.features[..., FEATURE_NAMES.index("probability_difference")]
        self.thin = uniform(b.requests, 1203)
        dense_ids = (b.requests[:, None].astype(np.uint64) * np.uint64(17) + np.arange(2 * (n_candidates - 3), dtype=np.uint64))
        self.random = {i: uniform(dense_ids, salt) for i, salt in enumerate((3457, 5897, 7507))}


def choose(block, method, param):
    b = block.batch
    a = b.actions
    if method in FIXED:
        return block.fixed_orders[method]
    cap = param["cap"]
    if method in ("personal_budget", "learned_dynamic"):
        cap = cap * block.factor[:, None]
    allowed = a.feasible & (a.loss <= cap + 1e-12) & (block.thin[:, None] < param["thin"])
    value = param["parameters"]
    if method == "mmr":
        gain = value * block.score_difference + (1 - value) * block.max_sim
        allowed &= gain > 0
    elif method == "novelty":
        gain = block.plain_cover + value * block.author_repeat - a.loss
        allowed &= gain > 0
    elif method in ("fixed_budget", "personal_budget"):
        gain = (1 - value) * block.category_pair + value * block.author_pair - a.loss
        allowed &= gain > 0
    elif method == "random":
        gain = block.random[value]
    else:
        scores = block.predictions[method]
        c, y, risk = (scores[name] for name in ("category_gain", "long_view_gain", "long_view_risk"))
        gain = c + .25 * y
        allowed &= (c > 0) & (y >= 0)
        if method != "no_risk":
            gain = gain - value["risk_penalty"] * risk
            allowed &= risk <= value["risk_cap"]
        allowed &= gain >= value["minimum"]
    return best_action(gain, allowed)


def outcome(block, method, choices):
    b = block.batch
    n = len(b.users)
    result = np.zeros((n, len(COLUMNS)))
    if method in FIXED:
        base = measure(b.actions.base, b.labels, b.category, b.author)
        candidate = measure(choices, b.labels, b.category, b.author)
        for j, key in enumerate(("long_view_categories", "long_views", "ndcg3")):
            result[:, j] = candidate[key] - base[key]
        result[:, 3] = np.any(choices != b.actions.base, axis=1)
        result[:, 4] = prediction_loss(choices, b.actions.base, b.probability)
        result[:, 5] = result[:, 4] > .015 + 1e-12
        result[:, 8] = distances(b.category, b.author, choices) - distances(b.category, b.author, b.actions.base)
    else:
        take = choices >= 0
        q = choices[take]
        result[take, 0] = b.d_category[take, q]
        result[take, 1] = b.d_relevance[take, q]
        result[take, 2] = b.d_ndcg[take, q]
        result[take, 3] = 1
        result[take, 4] = b.actions.loss[take, q]
        result[take, 8] = block.d_ild[take, q]
        result[~np.isfinite(b.ndcg_base), 2] = np.nan
    result[:, 6] = result[:, 1] < 0
    result[:, 7] = result[:, 1] > 0
    return result


def materialize(block, method, choices):
    return choices if method in FIXED else resulting_order(block.batch.actions, choices)


def use_model(acts, model, removed=()):
    if removed:
        # 训练和推理都清零完全相同的特征，保留相同的原精排分。
        from dataclasses import replace
        x = acts.features.copy()
        x[..., removed] = 0
        acts = replace(acts, features=x)
    return estimate(acts, model)
