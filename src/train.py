"""Step 5 + 7: Train, tune, compare and evaluate classifiers for P(default).

Models: Logistic Regression (baseline), Decision Tree, Random Forest, XGBoost
(falls back to sklearn HistGradientBoosting if the xgboost package is not installed - same algorithm family).

Design choices that matter for credibility:
  * Split is grouped by customer: the same customer never appears in both train and test, because a
    customer can hold several loans and shares identical bureau/transaction features across them.
  * 80/20 stratified split; 5-fold stratified-group CV on the 80% for tuning; the 20% test set is used once.
  * Decision threshold is chosen on out-of-fold TRAIN predictions to reach the PRD recall target (>= 0.70).

    python -m src.train
"""

import json
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src import config as C
from src.features import TARGET, build_master, disbursed_only, model_columns

warnings.filterwarnings("ignore")

try:
    from xgboost import XGBClassifier

    HAS_XGB = True
except Exception:  # pragma: no cover
    HAS_XGB = False

XGB_NAME = "XGBoost" if HAS_XGB else "XGBoost (sklearn HistGradientBoosting fallback)"


def make_preprocessor(nums, cats, scale):
    num_steps = [("impute", SimpleImputer(strategy="median"))]  # median imputation (PRD 13.3)
    if scale:
        num_steps.append(("scale", StandardScaler()))  # scaling only for Logistic Regression
    cat_steps = [
        ("impute", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]
    return ColumnTransformer([("num", Pipeline(num_steps), nums), ("cat", Pipeline(cat_steps), cats)])


def model_zoo(nums, cats, pos_weight):
    """name -> (pipeline, hyper-parameter search space)."""
    zoo = {
        "Logistic Regression": (
            Pipeline(
                [
                    ("prep", make_preprocessor(nums, cats, True)),
                    ("clf", LogisticRegression(max_iter=3000, class_weight="balanced", random_state=C.SEED)),
                ]
            ),
            {"clf__C": [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]},
        ),
        "Decision Tree": (
            Pipeline(
                [
                    ("prep", make_preprocessor(nums, cats, False)),
                    ("clf", DecisionTreeClassifier(class_weight="balanced", random_state=C.SEED)),
                ]
            ),
            {"clf__max_depth": [3, 4, 5, 6, 8], "clf__min_samples_leaf": [20, 40, 80, 120]},
        ),
        "Random Forest": (
            Pipeline(
                [
                    ("prep", make_preprocessor(nums, cats, False)),
                    (
                        "clf",
                        RandomForestClassifier(
                            n_estimators=300, class_weight="balanced_subsample", random_state=C.SEED, n_jobs=-1
                        ),
                    ),
                ]
            ),
            {
                "clf__max_depth": [4, 6, 8, 12],
                "clf__min_samples_leaf": [5, 10, 20, 40],
                "clf__max_features": ["sqrt", 0.3, 0.5],
            },
        ),
    }
    if HAS_XGB:
        boost = XGBClassifier(
            n_estimators=300,
            eval_metric="logloss",
            scale_pos_weight=pos_weight,
            random_state=C.SEED,
            n_jobs=-1,
            tree_method="hist",
        )
        space = {
            "clf__max_depth": [2, 3, 4, 5],
            "clf__learning_rate": [0.01, 0.03, 0.05, 0.1],
            "clf__n_estimators": [150, 300, 500],
            "clf__subsample": [0.7, 0.85, 1.0],
            "clf__colsample_bytree": [0.5, 0.7, 1.0],
            "clf__min_child_weight": [1, 5, 10],
            "clf__reg_lambda": [1, 5, 10],
        }
    else:
        boost = HistGradientBoostingClassifier(class_weight="balanced", random_state=C.SEED, early_stopping=False)
        space = {
            "clf__max_depth": [2, 3, 4],
            "clf__learning_rate": [0.01, 0.03, 0.05, 0.1],
            "clf__max_iter": [100, 200, 300],
            "clf__min_samples_leaf": [20, 40, 80],
            "clf__l2_regularization": [0.0, 1.0, 10.0],
        }
    zoo[XGB_NAME] = (Pipeline([("prep", make_preprocessor(nums, cats, False)), ("clf", boost)]), space)
    return zoo


def grouped_split(df, test_size=C.TEST_SIZE):
    """Stratified 80/20 split in which no customer appears on both sides."""
    n_splits = round(1 / test_size)
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=C.SEED)
    train_idx, test_idx = next(sgkf.split(df, df[TARGET], groups=df.customer_id))
    return train_idx, test_idx


def temporal_split(df, cutoff_month="2024-01"):
    """Out-of-time split: train on oldest ~18 months (< cutoff_month), test on newest ~6 months (>= cutoff_month)."""
    months = df["application_month"].values
    train_idx = np.where(months < cutoff_month)[0]
    test_idx = np.where(months >= cutoff_month)[0]
    return train_idx, test_idx


def threshold_for_recall(y, p, target=C.TARGET_RECALL):
    """Highest threshold that still achieves recall >= target (best precision at that recall)."""
    prec, rec, thr = precision_recall_curve(y, p)
    ok = np.where(rec[:-1] >= target)[0]
    return float(thr[ok[-1]]) if len(ok) else 0.5


def metrics_at(y, p, thr):
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return dict(
        threshold=round(thr, 4),
        accuracy=accuracy_score(y, pred),
        precision=precision_score(y, pred, zero_division=0),
        recall=recall_score(y, pred),
        f1=f1_score(y, pred),
        TN=int(tn),
        FP=int(fp),
        FN=int(fn),
        TP=int(tp),
    )


def run_training(verbose=True):
    df = build_master()
    d = disbursed_only(df)
    nums, cats = model_columns(df)
    feats = nums + cats
    tr, te = grouped_split(d)
    X, y, g = d[feats], d[TARGET].values, d.customer_id.values
    Xtr, ytr, gtr, Xte, yte = X.iloc[tr], y[tr], g[tr], X.iloc[te], y[te]
    assert not set(g[tr]) & set(g[te]), "customer leakage between train and test"
    pos_weight = float((ytr == 0).sum() / (ytr == 1).sum())
    cv = StratifiedGroupKFold(n_splits=C.CV_FOLDS, shuffle=True, random_state=C.SEED)
    if verbose:
        print(
            f"train {len(tr)} | test {len(te)} | default rate train {ytr.mean():.3f} test {yte.mean():.3f} | "
            f"features {len(nums)} numeric + {len(cats)} categorical | boosting backend: {XGB_NAME}"
        )

    rows, fitted, oof_train, test_proba, params = [], {}, {}, {}, {}
    for name, (pipe, space) in model_zoo(nums, cats, pos_weight).items():
        n_iter = min(14, int(np.prod([len(v) for v in space.values()])))
        search = RandomizedSearchCV(
            pipe, space, n_iter=n_iter, scoring="roc_auc", cv=cv, random_state=C.SEED, n_jobs=1, refit=True
        )
        search.fit(Xtr, ytr, groups=gtr)
        best = search.best_estimator_
        oof = cross_val_predict(best, Xtr, ytr, cv=cv, groups=gtr, method="predict_proba")[:, 1]
        p_te = best.predict_proba(Xte)[:, 1]
        thr = threshold_for_recall(ytr, oof)  # chosen WITHOUT looking at the test set
        m05, mtuned = metrics_at(yte, p_te, 0.5), metrics_at(yte, p_te, thr)
        rows.append(
            {
                "model": name,
                "cv_roc_auc": search.best_score_,
                "test_roc_auc": roc_auc_score(yte, p_te),
                "test_pr_auc": average_precision_score(yte, p_te),
                **{f"{k}@0.5": v for k, v in m05.items() if k != "threshold"},
                **{f"{k}@tuned": v for k, v in mtuned.items()},
            }
        )
        fitted[name], oof_train[name], test_proba[name], params[name] = best, oof, p_te, search.best_params_
        if verbose:
            print(
                f"{name:55s} CV-AUC {search.best_score_:.3f} | test AUC {rows[-1]['test_roc_auc']:.3f} | "
                f"recall@tuned {mtuned['recall']:.2f} precision {mtuned['precision']:.2f} (thr {thr:.3f})"
            )

    res = pd.DataFrame(rows).set_index("model")
    # Champion: best cross-validated ROC-AUC (PRD primary criterion); test set is only a final confirmation.
    champion = res.cv_roc_auc.idxmax()
    res["champion"] = res.index == champion
    res.round(4).to_csv(C.REPORT_DIR / "model_comparison.csv")
    log_to_mlflow(res, params, split="customer-grouped 80/20", n_train=len(tr), n_test=len(te))

    # Persist everything the downstream steps need
    joblib.dump(
        {
            "models": fitted,
            "champion": champion,
            "features": feats,
            "numeric": nums,
            "categorical": cats,
            "tuned_threshold": {n: float(res.loc[n, "threshold@tuned"]) for n in res.index},
        },
        C.MODEL_DIR / "all_models.pkl",
    )
    pd.DataFrame(
        {
            "customer_id": d.customer_id.values[te],
            "application_id": d.application_id.values[te],
            "y_true": yte,
            **{f"p_{n}": p for n, p in test_proba.items()},
        }
    ).to_csv(C.REPORT_DIR / "test_predictions.csv", index=False)
    temporal_res = run_temporal_validation(d=d, models=fitted, feats=feats, verbose=verbose)
    ablation = run_age_ablation(d=d, pipe=fitted[champion], verbose=verbose)
    json.dump(
        {
            "champion": champion,
            "best_params": {
                k: {a: (b.item() if hasattr(b, "item") else b) for a, b in v.items()} for k, v in params.items()
            },
            "boosting_backend": XGB_NAME,
            "n_train": int(len(tr)),
            "n_test": int(len(te)),
            "temporal_validation_auc": temporal_res["temporal_test_roc_auc"].round(4).to_dict(),
            "age_excluded_from_model": bool(C.EXCLUDE_AGE_FROM_MODEL),
            "age_ablation_cv_auc": ablation.set_index("variant")["cv_roc_auc"].round(4).to_dict(),
        },
        open(C.REPORT_DIR / "training_summary.json", "w"),
        indent=2,
    )
    return dict(
        df=df,
        d=d,
        res=res,
        temporal_res=temporal_res,
        fitted=fitted,
        champion=champion,
        feats=feats,
        nums=nums,
        cats=cats,
        tr=tr,
        te=te,
        oof_train=oof_train,
        test_proba=test_proba,
        ytr=ytr,
        yte=yte,
        cv=cv,
    )


def log_to_mlflow(res, params, split, n_train, n_test):
    """Log one MLflow run per model (parameters + metrics) when mlflow is installed; silently skip otherwise.
    View with:  mlflow ui --backend-store-uri sqlite:///mlflow.db   (then open http://127.0.0.1:5000)"""
    try:
        import mlflow
    except ImportError:
        print("[mlflow] not installed - skipping experiment tracking (pip install mlflow to enable)")
        return False
    mlflow.set_tracking_uri("sqlite:///" + (C.ROOT / "mlflow.db").as_posix())
    mlflow.set_experiment(C.MLFLOW_EXPERIMENT)
    for name, row in res.iterrows():
        with mlflow.start_run(run_name=name):
            mlflow.set_tags({"split": split, "champion": bool(row["champion"]), "age_excluded": C.EXCLUDE_AGE_FROM_MODEL})
            mlflow.log_params({k.replace("clf__", ""): v for k, v in params[name].items()})
            mlflow.log_params({"n_train": n_train, "n_test": n_test, "seed": C.SEED})
            mlflow.log_metrics(
                {
                    k.replace("@", "_at_").replace(".", "_"): float(v)
                    for k, v in row.items()
                    if k != "champion" and isinstance(v, (int, float, np.floating, np.integer))
                }
            )
    print(f"[mlflow] logged {len(res)} runs to {C.ROOT / 'mlflow.db'} (experiment '{C.MLFLOW_EXPERIMENT}')")
    return True


def run_age_ablation(d=None, pipe=None, verbose=True):
    """Fairness decision support: champion CV ROC-AUC with vs without `age` as an input (same CV folds)."""
    if d is None:
        d = disbursed_only(build_master())
    if pipe is None:
        bundle = joblib.load(C.MODEL_DIR / "all_models.pkl")
        pipe = bundle["models"][bundle["champion"]]
    tr, _ = grouped_split(d)
    dtr = d.iloc[tr]
    cv = StratifiedGroupKFold(n_splits=C.CV_FOLDS, shuffle=True, random_state=C.SEED)
    rows = []
    for variant, excl in (("with age", False), ("without age", True)):
        nums, cats = model_columns(d, exclude_age=excl)
        est = clone(pipe)
        est.set_params(
            prep__transformers=[(n, t, nums if n == "num" else cats) for n, t, _ in est.named_steps["prep"].transformers]
        )
        oof = cross_val_predict(est, dtr[nums + cats], dtr[TARGET], cv=cv, groups=dtr.customer_id, method="predict_proba")[
            :, 1
        ]
        rows.append({"variant": variant, "n_features": len(nums + cats), "cv_roc_auc": roc_auc_score(dtr[TARGET], oof)})
    out = pd.DataFrame(rows)
    out["delta_vs_with_age"] = out.cv_roc_auc - out.cv_roc_auc.iloc[0]
    out["decision"] = np.where(out.variant == "without age", "adopted" if C.EXCLUDE_AGE_FROM_MODEL else "not adopted", "")
    out.round(4).to_csv(C.REPORT_DIR / "age_ablation.csv", index=False)
    if verbose:
        print("[age ablation]\n", out.round(4).to_string(index=False))
    return out


def run_temporal_validation(d=None, models=None, feats=None, cutoff_month="2024-01", verbose=True):
    """Fit each tuned pipeline on oldest ~18 months and evaluate on newest ~6 months."""
    if models is None or feats is None:
        bundle = joblib.load(C.MODEL_DIR / "all_models.pkl")
        models, feats = bundle["models"], bundle["features"]
    if d is None:
        d = disbursed_only(build_master())
    tr, te = temporal_split(d, cutoff_month=cutoff_month)
    Xtr, ytr, gtr = d.iloc[tr][feats], d.iloc[tr][TARGET].values, d.iloc[tr]["customer_id"].values
    Xte, yte = d.iloc[te][feats], d.iloc[te][TARGET].values
    cv = StratifiedGroupKFold(n_splits=C.CV_FOLDS, shuffle=True, random_state=C.SEED)
    rows = []
    for name, pipe in models.items():
        est = clone(pipe)
        oof = cross_val_predict(est, Xtr, ytr, cv=cv, groups=gtr, method="predict_proba")[:, 1]
        thr = threshold_for_recall(ytr, oof)
        est.fit(Xtr, ytr)
        p_te = est.predict_proba(Xte)[:, 1]
        mtuned = metrics_at(yte, p_te, thr)
        rows.append(
            {
                "model": name,
                "train_months": f"{d.iloc[tr]['application_month'].min()}..{d.iloc[tr]['application_month'].max()}",
                "test_months": f"{d.iloc[te]['application_month'].min()}..{d.iloc[te]['application_month'].max()}",
                "n_train": int(len(tr)),
                "n_test": int(len(te)),
                "temporal_cv_roc_auc": roc_auc_score(ytr, oof),
                "temporal_test_roc_auc": roc_auc_score(yte, p_te),
                "temporal_test_pr_auc": average_precision_score(yte, p_te),
                "threshold@tuned": mtuned["threshold"],
                "recall@tuned": mtuned["recall"],
                "precision@tuned": mtuned["precision"],
                "f1@tuned": mtuned["f1"],
            }
        )
        if verbose:
            print(
                f"[temporal] {name:25s} train-CV {rows[-1]['temporal_cv_roc_auc']:.3f} | "
                f"OOT test AUC {rows[-1]['temporal_test_roc_auc']:.3f} | recall {mtuned['recall']:.2f}"
            )
    tres = pd.DataFrame(rows).set_index("model")
    tres.round(4).to_csv(C.REPORT_DIR / "temporal_validation.csv")
    return tres


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--temporal-only", action="store_true")
    args = ap.parse_args()
    pd.set_option("display.width", 250)
    if args.temporal_only:
        print(run_temporal_validation().round(3).to_string())
    else:
        out = run_training()
        print(out["res"].round(3).T.to_string())
        print("\nTemporal validation:\n", out["temporal_res"].round(3).to_string())
        print("\nChampion:", out["champion"])
