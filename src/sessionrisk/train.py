"""Compare Logistic Regression and HistGradientBoostingClassifier using StratifiedGroupKFold on accounts.
Use PR-AUC for evaluation and train the final model (Logistic Regression) on full data.
Save the artifact in models/model.joblib and metadata in models/model_meta.json.

Run:  make train      (or: PYTHONPATH=src .venv/bin/python -m sessionrisk.train)
"""

import json
import platform
import sys
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import sklearn
import statsmodels.api as sm
from scipy.stats import chi2
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


from sessionrisk import config
from sessionrisk.features import CATEGORIES, FEATURE_COLUMNS, featurize_frame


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
    ]) # L1 regularization handles feature selection.


def report_features(name: str, model, columns: list[str], X, y) -> None:
    result = permutation_importance(model, X, y, n_repeats=5, scoring="average_precision", random_state=0)
    pairs = sorted(zip(columns, result.importances_mean), key=lambda x: x[1], reverse=True)
    print(f"\n{name} feature importances (permutation, train set):")
    for feat, imp in pairs:
        print(f"  {feat:<45} {imp:.4f}")


def significance_report(model: Pipeline, columns: list[str], X, y) -> None:
    """Wald test for numeric features, LRT for categorical groups, on non-zero LR features."""
    coefs = model.named_steps["clf"].coef_[0]
    nonzero_cols = [c for c, coef in zip(columns, coefs) if coef != 0.0]
    if not nonzero_cols:
        print("\nSignificance tests: no non-zero features to test.")
        return

    imputer = model.named_steps["imputer"]
    scaler = model.named_steps["scaler"]
    X_transformed = pd.DataFrame(
        scaler.transform(imputer.transform(X)),
        columns=columns,
    )[nonzero_cols]

    # Split non-zero columns into categorical dummies (grouped) and numerics
    cat_groups: dict[str, list[str]] = {}
    for col in CATEGORIES:
        dummies = [c for c in nonzero_cols if c.startswith(f"{col}=")]
        if dummies:
            cat_groups[col] = dummies
    cat_dummy_cols = {c for cols in cat_groups.values() for c in cols}
    numeric_cols = [c for c in nonzero_cols if c not in cat_dummy_cols]

    full_model = sm.Logit(y, sm.add_constant(X_transformed)).fit(disp=False)

    if numeric_cols:
        summary = full_model.summary2().tables[1]
        print(f"\nWald test — numeric features ({len(numeric_cols)}):")
        print(summary.loc[numeric_cols, ["Coef.", "Std.Err.", "z", "P>|z|"]].to_string())

    if cat_groups:
        print(f"\nLRT — categorical groups:")
        print(f"  {'group':<25}  {'df':>4}  {'chi2':>8}  {'p-value':>10}")
        for group, dummies in cat_groups.items():
            reduced = sm.Logit(y, sm.add_constant(X_transformed.drop(columns=dummies))).fit(disp=False)
            lr_stat = 2 * (full_model.llf - reduced.llf)
            p_val = chi2.sf(lr_stat, df=len(dummies))
            print(f"  {group:<25}  {len(dummies):>4}  {lr_stat:>8.3f}  {p_val:>10.4f}")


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
        p80s = []
        for fold, (tr, va) in enumerate(cv.split(X, y, groups), 1):
            model = factory().fit(X.iloc[tr], y[tr])
            p_va = model.predict_proba(X.iloc[va])[:, 1]
            pr_tr = average_precision_score(y[tr], model.predict_proba(X.iloc[tr])[:, 1])
            pr_va = average_precision_score(y[va], p_va)
            pr.append(pr_va)
            prec, rec, _ = precision_recall_curve(y[va], p_va)
            # prec/rec are ordered high-to-low recall; find first point where recall <= 0.8
            idx = np.searchsorted(-rec, -0.8)
            p80 = float(prec[idx]) if idx < len(prec) else float("nan")
            p80s.append(p80)
            print(f"  fold {fold}: train {pr_tr:.3f} | val {pr_va:.3f} | gap {pr_tr - pr_va:+.3f} | P@R80 {p80:.3f} | val positives {y[va].sum()}")
        print(f"  val PR-AUC  {np.mean(pr):.3f} +/- {np.std(pr):.3f}   P@R80 {np.nanmean(p80s):.3f} +/- {np.nanstd(p80s):.3f}   (random baseline = {y.mean():.3f})")
        cv_results[name] = {"pr": pr}
        

    # Final model on all data + artifact 
    hgbc = make_hgbc().fit(X, y)
    lr_model = make_lr().fit(X, y)
    report_features("HGBC", hgbc, list(X.columns), X, y)
    significance_report(lr_model, list(X.columns), X, y)

    config.MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    # Logistic regression is simpler and perform better than HGBC. So use it as the final model.
    joblib.dump(lr_model, config.MODEL_PATH) 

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
