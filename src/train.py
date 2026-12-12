"""Train, compare and save a breast-cancer diagnosis classifier.

Run:  python -m src.train
Outputs:
    models/model.joblib          fitted sklearn Pipeline + metadata
    reports/metrics.json         cross-validation and hold-out metrics
    reports/figures/*.png        ROC curve, confusion matrix, feature importance
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "model.joblib"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
SEED = 42

# Text and mark colours (validated categorical palette, slot 1 = blue)
INK, INK_2, SERIES_1 = "#191919", "#666666", "#257de0"


def candidate_models() -> dict[str, Pipeline]:
    """Every candidate is a full pipeline so scaling never leaks across CV folds."""
    return {
        "logistic_regression": Pipeline([
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(C=1.0, max_iter=5000, random_state=SEED)),
        ]),
        "svm_rbf": Pipeline([
            ("scale", StandardScaler()),
            ("clf", SVC(C=3.0, probability=True, random_state=SEED)),
        ]),
        "random_forest": Pipeline([
            ("clf", RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1)),
        ]),
        "gradient_boosting": Pipeline([
            ("clf", GradientBoostingClassifier(random_state=SEED)),
        ]),
    }


def style_axes(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_2)
    ax.tick_params(colors=INK_2)
    ax.title.set_color(INK)
    ax.xaxis.label.set_color(INK_2)
    ax.yaxis.label.set_color(INK_2)


def main() -> dict:
    data = load_breast_cancer(as_frame=True)
    X, y_raw = data.data, data.target
    # sklearn encodes 0 = malignant, 1 = benign. We flip so the positive class
    # (1) is "malignant": recall then means "share of cancers we caught".
    y = 1 - y_raw
    feature_names = list(X.columns)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    scoring = ["roc_auc", "recall", "f1", "accuracy"]
    cv_results: dict[str, dict[str, float]] = {}
    for name, model in candidate_models().items():
        scores = cross_validate(model, X_train, y_train, cv=cv, scoring=scoring)
        cv_results[name] = {
            m: round(float(np.mean(scores[f"test_{m}"])), 4) for m in scoring
        } | {"roc_auc_std": round(float(np.std(scores["test_roc_auc"])), 4)}
        print(f"{name:22s} AUC={cv_results[name]['roc_auc']:.4f} "
              f"recall={cv_results[name]['recall']:.4f}")

    # Select on ROC-AUC, break ties on recall (missing a cancer is the costly error).
    best_name = max(cv_results, key=lambda n: (cv_results[n]["roc_auc"], cv_results[n]["recall"]))
    best = candidate_models()[best_name].fit(X_train, y_train)

    proba = best.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    test_metrics = {
        "roc_auc": round(float(roc_auc_score(y_test, proba)), 4),
        "recall_malignant": round(float(recall_score(y_test, pred)), 4),
        "f1_malignant": round(float(f1_score(y_test, pred)), 4),
        "accuracy": round(float(accuracy_score(y_test, pred)), 4),
    }
    print(f"\nSelected: {best_name}\nHold-out: {test_metrics}")
    print(classification_report(y_test, pred, target_names=["benign", "malignant"]))

    # ---- Figures -------------------------------------------------------
    FIGURES.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(5, 5), dpi=150)
    fpr, tpr, _ = roc_curve(y_test, proba)
    ax.plot(fpr, tpr, color=SERIES_1, lw=2,
            label=f"{best_name.replace('_', ' ')} (AUC = {test_metrics['roc_auc']:.3f})")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate (recall)")
    ax.legend(frameon=False, loc="lower right")
    ax.plot([0, 1], [0, 1], ls="--", color=INK_2, lw=1)
    ax.set_title("ROC curve - hold-out test set")
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(FIGURES / "roc_curve.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.5, 4), dpi=150)
    ConfusionMatrixDisplay.from_predictions(
        y_test, pred, display_labels=["benign", "malignant"], cmap="Blues", ax=ax, colorbar=False
    )
    ax.set_title("Confusion matrix - hold-out test set")
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(FIGURES / "confusion_matrix.png")
    plt.close(fig)

    imp = permutation_importance(best, X_test, y_test, scoring="roc_auc",
                                 n_repeats=20, random_state=SEED)
    order = np.argsort(imp.importances_mean)[::-1][:10][::-1]
    fig, ax = plt.subplots(figsize=(6, 4.5), dpi=150)
    ax.barh([feature_names[i] for i in order], imp.importances_mean[order],
            color=SERIES_1, height=0.6)
    ax.set_xlabel("Mean drop in ROC-AUC when feature is shuffled")
    ax.set_title("Top 10 features (permutation importance)")
    ax.grid(axis="x", color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(FIGURES / "feature_importance.png")
    plt.close(fig)

    # ---- Persist -------------------------------------------------------
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "pipeline": best,
            "model_name": best_name,
            "feature_names": feature_names,
            "classes": {0: "benign", 1: "malignant"},
            "threshold": 0.5,
            "test_metrics": test_metrics,
        },
        MODEL_PATH,
    )
    metrics = {"selected_model": best_name, "cv": cv_results, "test": test_metrics,
               "n_train": int(len(X_train)), "n_test": int(len(X_test))}
    (REPORTS / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # A real, malignant example from the test set for docs and tests
    sample = X_test[y_test == 1].iloc[0].round(5).to_dict()
    (ROOT / "examples" / "sample_request.json").write_text(
        json.dumps({"features": sample}, indent=2)
    )
    print(f"Saved model to {MODEL_PATH.relative_to(ROOT)}")
    return metrics


if __name__ == "__main__":
    main()
