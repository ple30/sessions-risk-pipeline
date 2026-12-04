"""Train the baseline model, evaluate it honestly, and save the artifact.

Run:  make train      (or: PYTHONPATH=src .venv/bin/python -m sessionrisk.train)

Evaluation choice: the stream file contains accounts that never appear in training, so
the validation split must also hold out whole accounts. A random row split would let the
model recognise accounts it has already seen and give an optimistic score.
StratifiedGroupKFold keeps every account in one fold and balances the positive rate.
"""
import json
import platform
import sys
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


from sessionrisk import config
from sessionrisk.features import FEATURE_COLUMNS, featurize_frame


def make_hgbc() -> HistGradientBoostingClassifier:
    # Handles NaN natively. Not tuned, just a reasonable starting point.
    return HistGradientBoostingClassifier(
        learning_rate=0.5, max_iter=200, max_depth=4, l2_regularization=1.0, random_state=0
    )


def make_lr() -> Pipeline:
    # LR can't handle NaN, so impute then scale before the classifier.
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(l1_ratio=1, solver="liblinear", C=0.1, max_iter=1000, random_state=0)),
    ])


def report_features(name: str, model, columns: list[str], X, y) -> None:
    """Print the features that the model actually used (non-zero coefficients for LR, permutation importance for HGBC)."""
    if isinstance(model, Pipeline):
        coefs = model.named_steps["clf"].coef_[0]
        pairs = sorted(zip(columns, coefs), key=lambda x: abs(x[1]), reverse=True)
        nonzero = [(f, c) for f, c in pairs if c != 0.0]
        print(f"\n{name} non-zero features after L1 regularization ({len(nonzero)}/{len(columns)}):")
        for feat, coef in nonzero:
            print(f"  {feat:<45} {coef:+.4f}")
    else:
        result = permutation_importance(model, X, y, n_repeats=5, scoring="average_precision", random_state=0)
        pairs = sorted(zip(columns, result.importances_mean), key=lambda x: x[1], reverse=True)
        print(f"\n{name} feature importances:")
        for feat, imp in pairs:
            print(f"  {feat:<45} {imp:.4f}")


def main() -> None:
    if not config.TRAIN_PATH.exists():
        sys.exit(f"FATAL: training file not found: {config.TRAIN_PATH}")

    # dtype=str so rows look exactly like what the stream reader produces.
    df = pd.read_csv(config.TRAIN_PATH, dtype=str, keep_default_na=False)
    y = df["label"].astype(int).to_numpy()
    groups = df["account_id"].to_numpy()

    X, issues = featurize_frame(df)
    n_with_issues = sum(1 for i in issues if i)
    print(f"Rows: {len(df):,} | positives: {y.sum()} ({y.mean():.1%}) | rows with feature issues: {n_with_issues}")

    # Model selection: use StratifiedGroupKFold to hold out whole accounts in each fold.
    candidates = {"HGBC": make_hgbc, "LR": make_lr}
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    cv_results: dict[str, dict] = {}

    for name, factory in candidates.items():
        pr = []
        print(f"\n{name}")
        for fold, (tr, va) in enumerate(cv.split(X, y, groups), 1):
            model = factory().fit(X.iloc[tr], y[tr])
            p = model.predict_proba(X.iloc[va])[:, 1]
            pr.append(average_precision_score(y[va], p))
            print(f"  fold {fold}: PR-AUC {pr[-1]:.3f} | val positives {y[va].sum()}")
        print(f"  PR-AUC  {np.mean(pr):.3f} +/- {np.std(pr):.3f}   (random baseline = {y.mean():.3f})")
        cv_results[name] = {"pr": pr}
        

    # --- Final model on all data + artifact (HGBC) ----------------------------------
    model = make_hgbc().fit(X, y)
    lr_full = make_lr().fit(X, y)
    report_features("HGBC", model, list(X.columns), X, y)
    report_features("LR", lr_full, list(X.columns), X, y)

    config.MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, config.MODEL_PATH)

    meta = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_train_rows": int(len(df)),
        "positive_rate": float(y.mean()),
        "feature_columns": FEATURE_COLUMNS,
        "cv": {
            "scheme": "StratifiedGroupKFold(5) by account_id",
            **{
                name: {
                    "pr_auc_mean": float(np.mean(r["pr"])), "pr_auc_std": float(np.std(r["pr"])),
                }
                for name, r in cv_results.items()
            },
        },
        "versions": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
    }
    config.META_PATH.write_text(json.dumps(meta, indent=2))
    print(f"\nSaved {config.MODEL_PATH.name} and {config.META_PATH.name} in {config.MODEL_PATH.parent}")


if __name__ == "__main__":
    main()
