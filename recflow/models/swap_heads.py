"""Three-way models for category gain and long-view gain."""

from sklearn.ensemble import HistGradientBoostingClassifier


def fit_heads(features, category_delta, long_view_delta, *, params, seed):
    return {
        name: HistGradientBoostingClassifier(**params, early_stopping=False, random_state=seed).fit(features, labels)
        for name, labels in (("category", category_delta), ("relevance", long_view_delta))
    }
