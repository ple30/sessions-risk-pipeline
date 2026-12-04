"""Feature selection using per-feature PR-AUC against the session risk label.

Usage (from the repo root):
    PYTHONPATH=src .venv/bin/python -m sessionrisk.feature_selection
"""
import pandas as pd
from sklearn.metrics import average_precision_score

from sessionrisk.config import TRAIN_PATH
from sessionrisk.features import FEATURE_COLUMNS, featurize_frame


def score_features(X: pd.DataFrame, y: pd.Series) -> pd.Series:
    """Return PR-AUC for each feature in X, scored individually against y.

    NaNs are imputed with the column median before scoring.
    """
    scores = {}
    for col in FEATURE_COLUMNS:
        vals = X[col].fillna(X[col].median())
        # Skip constant columns — average_precision_score is undefined there
        if vals.nunique() < 2:
            scores[col] = float("nan")
            continue
        scores[col] = max(
            average_precision_score(y, vals),
            average_precision_score(y, -vals),
        )
    return pd.Series(scores, name="pr_auc").sort_values(ascending=False)


def run() -> pd.Series:
    df = pd.read_csv(TRAIN_PATH, dtype=str, keep_default_na=False)
    y = df["label"].astype(int)

    X, issues_per_row = featurize_frame(df)

    n_issues = sum(len(i) for i in issues_per_row)
    if n_issues:
        print(f"[warn] {n_issues} data issues across {len(df)} rows (see featurize_frame)")

    baseline = y.mean()
    print(f"\nBaseline PR-AUC (random): {baseline:.4f}  (= label prevalence)")
    print(f"Total features scored:    {len(FEATURE_COLUMNS)}\n")

    scores = score_features(X, y)
    print(scores.to_string())
    return scores


if __name__ == "__main__":
    run()
