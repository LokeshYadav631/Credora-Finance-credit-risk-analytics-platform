"""Step 7 + 9: Model evaluation figures, explainability and business-insight tables.
Re-uses the deterministic split from src.train, so it can run independently once models/all_models.pkl exists."""

import json

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
from sklearn.metrics import ConfusionMatrixDisplay, precision_recall_curve, roc_auc_score, roc_curve

from src import config as C
from src.features import TARGET, build_master, disbursed_only
from src.train import grouped_split

sns.set_theme(style="whitegrid", context="notebook")


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / f"{name}.png", dpi=130)
    plt.close(fig)


def bootstrap_auc(y, p, n=1000, seed=C.SEED):
    rng = np.random.default_rng(seed)
    idx = np.arange(len(y))
    out = []
    for _ in range(n):
        b = rng.choice(idx, len(idx))
        if y[b].min() != y[b].max():
            out.append(roc_auc_score(y[b], p[b]))
    return np.percentile(out, [2.5, 97.5])


def profit_analysis(interest_margin=0.12, lgd=0.60):
    """Expected-profit cut-off curve and sensitivity table under explicit illustrative margin/LGD assumptions."""
    sa_path = C.DASH_DIR / "scored_applications.csv"
    if not sa_path.exists():
        return None, None
    sa = pd.read_csv(sa_path)
    disb = sa[sa[TARGET].notna()].copy()
    cutoffs = [15, 20, 25, 30, 35, 40, 45, 50, 60, 100]
    rows = []
    for cut in cutoffs:
        kept = disb[disb["risk_score"] <= cut]
        good_kept = int((kept[TARGET] == 0).sum())
        def_kept = int((kept[TARGET] == 1).sum())
        good_val = float(kept.loc[kept[TARGET] == 0, "approved_amount"].sum())
        def_val = float(kept.loc[kept[TARGET] == 1, "approved_amount"].sum())
        profit_units = interest_margin * good_kept - lgd * def_kept
        profit_cr = (interest_margin * good_val - lgd * def_val) / 1e7
        rows.append(
            {
                "max_score_approved": cut,
                "loans_kept": len(kept),
                "approval_share_pct": round(len(kept) / len(disb) * 100, 1),
                "good_loans_kept": good_kept,
                "defaults_accepted": def_kept,
                "expected_profit_units": round(profit_units, 2),
                "expected_profit_cr": round(profit_cr, 2),
                "assumed_margin": interest_margin,
                "assumed_lgd": lgd,
            }
        )
    curve = pd.DataFrame(rows)
    curve.to_csv(C.REPORT_DIR / "profit_threshold_curve.csv", index=False)

    sens_rows = []
    for m in (0.08, 0.12, 0.16):
        for l_val in (0.45, 0.60, 0.75):
            best_u = max(
                (
                    (
                        c,
                        m * (disb.loc[disb["risk_score"] <= c, TARGET] == 0).sum()
                        - l_val * (disb.loc[disb["risk_score"] <= c, TARGET] == 1).sum(),
                    )
                    for c in cutoffs
                ),
                key=lambda x: x[1],
            )
            best_v = max(
                (
                    (
                        c,
                        (
                            m * disb.loc[(disb["risk_score"] <= c) & (disb[TARGET] == 0), "approved_amount"].sum()
                            - l_val * disb.loc[(disb["risk_score"] <= c) & (disb[TARGET] == 1), "approved_amount"].sum()
                        )
                        / 1e7,
                    )
                    for c in cutoffs
                ),
                key=lambda x: x[1],
            )
            sens_rows.append(
                {
                    "assumed_margin": m,
                    "assumed_lgd": l_val,
                    "optimal_cutoff_units": int(best_u[0]),
                    "max_profit_units": round(float(best_u[1]), 2),
                    "optimal_cutoff_value": int(best_v[0]),
                    "max_profit_cr": round(float(best_v[1]), 2),
                }
            )
    sens = pd.DataFrame(sens_rows)
    sens.to_csv(C.REPORT_DIR / "profit_sensitivity.csv", index=False)
    return curve, sens


def evaluate(verbose=True):
    bundle = joblib.load(C.MODEL_DIR / "all_models.pkl")
    models, champ, feats = bundle["models"], bundle["champion"], bundle["features"]
    d = disbursed_only(build_master())
    tr, te = grouped_split(d)
    Xte, yte = d.iloc[te][feats], d.iloc[te][TARGET].values
    res = pd.read_csv(C.REPORT_DIR / "model_comparison.csv", index_col=0)
    proba = {n: m.predict_proba(Xte)[:, 1] for n, m in models.items()}
    thr = bundle["tuned_threshold"]
    colors = dict(zip(models, ["#264653", "#e9c46a", "#2a9d8f", "#e76f51"]))

    # ---- ROC + PR curves
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    for n, p in proba.items():
        fpr, tpr, _ = roc_curve(yte, p)
        ax[0].plot(fpr, tpr, c=colors[n], lw=2, label=f"{n.split(' (')[0]} (AUC {roc_auc_score(yte, p):.3f})")
        pr, rc, _ = precision_recall_curve(yte, p)
        ax[1].plot(rc, pr, c=colors[n], lw=2)
    ax[0].plot([0, 1], [0, 1], "k--", lw=1)
    ax[0].set_title("ROC curves - held-out test set")
    ax[0].set_xlabel("False positive rate")
    ax[0].set_ylabel("True positive rate")
    ax[0].legend(loc="lower right")
    ax[1].axhline(yte.mean(), c="k", ls="--", lw=1)
    ax[1].set_title("Precision-recall curves")
    ax[1].set_xlabel("Recall")
    ax[1].set_ylabel("Precision")
    _save(fig, "11_roc_pr_curves")

    # ---- Model comparison bars
    m = res[["test_roc_auc", "accuracy@tuned", "precision@tuned", "recall@tuned", "f1@tuned"]]
    m.columns = ["ROC-AUC", "Accuracy", "Precision", "Recall", "F1"]
    fig, ax = plt.subplots(figsize=(11, 4.5))
    m.rename(index=lambda s: s.split(" (")[0]).T.plot(kind="bar", ax=ax, color=list(colors.values()), width=0.8)
    ax.set_title("Model comparison on the held-out test set (threshold tuned for recall >= 0.70 on training folds)")
    ax.set_ylim(0, 1)
    plt.xticks(rotation=0)
    _save(fig, "12_model_comparison")

    # ---- Confusion matrices (all models) + champion
    fig, ax = plt.subplots(1, len(models), figsize=(4.2 * len(models), 4))
    for a, (n, p) in zip(ax, proba.items()):
        ConfusionMatrixDisplay.from_predictions(
            yte, (p >= thr[n]).astype(int), display_labels=["Repaid", "Default"], cmap="Blues", ax=a, colorbar=False
        )
        a.set_title(n.split(" (")[0] + f"\nthr={thr[n]:.2f}", fontsize=10)
        a.grid(False)
    _save(fig, "13_confusion_matrices")

    # ---- Champion: threshold trade-off table
    p = proba[champ]
    rows = []
    for t in np.arange(0.20, 0.71, 0.05):
        pred = p >= t
        tp = (pred & (yte == 1)).sum()
        fp = (pred & (yte == 0)).sum()
        fn = ((~pred) & (yte == 1)).sum()
        rows.append(
            dict(
                threshold=round(t, 2),
                flagged_pct=round(pred.mean() * 100, 1),
                recall=round(tp / (tp + fn), 3),
                precision=round(tp / max(tp + fp, 1), 3),
                defaulters_missed=int(fn),
                good_borrowers_rejected=int(fp),
            )
        )
    sweep = pd.DataFrame(rows)
    sweep.to_csv(C.REPORT_DIR / "threshold_tradeoff_champion.csv", index=False)

    # ---- Feature importance: permutation (on test) + native
    pi = permutation_importance(models[champ], Xte, yte, scoring="roc_auc", n_repeats=15, random_state=C.SEED, n_jobs=1)
    imp = pd.DataFrame(
        {"feature": feats, "perm_importance_auc_drop": pi.importances_mean, "std": pi.importances_std}
    ).sort_values("perm_importance_auc_drop", ascending=False)
    clf = models[champ].named_steps["clf"]
    names = [n.split("__", 1)[1] for n in models[champ].named_steps["prep"].get_feature_names_out()]
    native = None
    if hasattr(clf, "coef_"):
        native = pd.Series(clf.coef_[0], index=names).rename("standardised_coefficient")
    elif hasattr(clf, "feature_importances_"):
        native = pd.Series(clf.feature_importances_, index=names).rename("native_importance")
    imp.to_csv(C.REPORT_DIR / "feature_importance_permutation.csv", index=False)
    if native is not None:
        native.sort_values(key=abs, ascending=False).to_csv(C.REPORT_DIR / "feature_importance_native.csv")
    top = imp.head(15).iloc[::-1]
    fig, ax = plt.subplots(1, 2, figsize=(14, 6))
    ax[0].barh(top.feature, top.perm_importance_auc_drop, xerr=top["std"], color="#264653")
    ax[0].set_title(f"Permutation importance - {champ.split(' (')[0]}\n(drop in test ROC-AUC when feature is shuffled)")
    if native is not None:
        nt = native.reindex(native.abs().sort_values(ascending=False).head(15).index).iloc[::-1]
        ax[1].barh(nt.index, nt.values, color=np.where(nt.values > 0, "#e76f51", "#2a9d8f"))
        ax[1].set_title("Model coefficients (standardised)\nred = raises default risk, green = lowers it")
    _save(fig, "14_feature_importance")

    # ---- SHAP (optional: only if the package is installed)
    shap_note = "shap not installed - permutation importance used"
    try:
        import shap

        prep = models[champ].named_steps["prep"]
        Z = prep.transform(Xte)
        expl = shap.Explainer(models[champ].named_steps["clf"], prep.transform(d.iloc[tr][feats]))
        sv = expl(Z)
        shap.summary_plot(sv, Z, feature_names=names, show=False, max_display=15)
        plt.tight_layout()
        plt.savefig(C.FIG_DIR / "15_shap_summary.png", dpi=130, bbox_inches="tight")
        plt.close()
        shap_note = "SHAP summary saved"
    except Exception:
        pass

    # ---- Calibration
    sc = joblib.load(C.MODEL_DIR / "default_model.pkl") if (C.MODEL_DIR / "default_model.pkl").exists() else None
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot([0, 1], [0, 1], "k--")
    fr, mp = calibration_curve(yte, p, n_bins=8, strategy="quantile")
    ax.plot(mp, fr, "o-", c="#e76f51", label="raw (class-weighted)")
    if sc is not None:
        fr, mp = calibration_curve(yte, sc["calibrator"].predict(p), n_bins=8, strategy="quantile")
        ax.plot(mp, fr, "s-", c="#2a9d8f", label="after Platt calibration")
    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Observed default rate")
    ax.set_title("Calibration (test set)")
    ax.legend()
    _save(fig, "16_calibration")

    # ---- Bootstrap CI + summary JSON
    lo, hi = bootstrap_auc(yte, p)
    curve, sens = profit_analysis()
    best_profit_cutoff = (
        int(curve.loc[curve["expected_profit_units"].idxmax(), "max_score_approved"]) if curve is not None else None
    )
    summary = {
        "champion": champ,
        "test_auc": float(roc_auc_score(yte, p)),
        "test_auc_95ci": [float(lo), float(hi)],
        "meets_prd_auc_0.80": bool(roc_auc_score(yte, p) >= C.TARGET_AUC),
        "shap": shap_note,
        "cv_auc_all_models": res.cv_roc_auc.round(4).to_dict(),
        "n_test": int(len(yte)),
        "test_defaulters": int(yte.sum()),
        "profit_optimal_cutoff_12m_60lgd": best_profit_cutoff,
    }
    json.dump(summary, open(C.REPORT_DIR / "evaluation_summary.json", "w"), indent=2)
    if verbose:
        print(json.dumps(summary, indent=2))
        print(sweep.to_string(index=False))
        print(imp.head(12).round(4).to_string(index=False))
    return summary, sweep, imp


if __name__ == "__main__":
    evaluate()
