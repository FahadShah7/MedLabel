"""5-fold stratified cross-validation of every training config on the training split only.

Picks a model without looking at the test set, and shows how much macro-F1 varies between folds.
Logs one MLflow run per config to the `medlabel-cv` experiment plus a summary run with a chart.
Does not change the saved or registered model.
"""

import os

import matplotlib
import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, cross_validate

from src.train import CONFIGS, DATA_DIR, DEFAULTS, build_pipeline, make_text

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

EXPERIMENT = "medlabel-cv"
FOLDS = 5
SEED = 42


def main():
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    folds = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment(EXPERIMENT)
    rows = []
    for raw_cfg in CONFIGS:
        cfg = {**DEFAULTS, **raw_cfg}
        X_train = make_text(train, cfg["input"])
        scores = cross_validate(
            build_pipeline(cfg),
            X_train,
            train["label"],
            cv=folds,
            scoring={"macro_f1": "f1_macro", "accuracy": "accuracy"},
        )
        pipe = build_pipeline(cfg).fit(X_train, train["label"])
        test_f1 = f1_score(
            test["label"], pipe.predict(make_text(test, cfg["input"])), average="macro"
        )
        row = {
            "config": cfg["name"],
            "cv_macro_f1_mean": float(scores["test_macro_f1"].mean()),
            "cv_macro_f1_std": float(scores["test_macro_f1"].std()),
            "cv_accuracy_mean": float(scores["test_accuracy"].mean()),
            "test_macro_f1": float(test_f1),
        }
        rows.append(row)
        with mlflow.start_run(run_name=f"cv_{cfg['name']}"):
            mlflow.set_tags({"stage": "cross_validation", "model_family": cfg["model"]})
            mlflow.log_params(
                {**{k: str(v) for k, v in cfg.items() if k != "name"}, "folds": FOLDS, "seed": SEED}
            )
            mlflow.log_metrics({k: v for k, v in row.items() if k != "config"})
            for i, s in enumerate(scores["test_macro_f1"]):
                mlflow.log_metric("fold_macro_f1", float(s), step=i + 1)
        print(
            f"{cfg['name']:<28} cv={row['cv_macro_f1_mean']:.3f} ± {row['cv_macro_f1_std']:.3f}"
            f"  test={row['test_macro_f1']:.3f}"
        )

    summary = pd.DataFrame(rows).sort_values("cv_macro_f1_mean", ascending=False)
    summary["cv_rank"] = range(1, len(summary) + 1)
    summary["test_rank"] = summary["test_macro_f1"].rank(ascending=False, method="min").astype(int)
    with mlflow.start_run(run_name="cv_summary"):
        mlflow.set_tags({"stage": "cross_validation"})
        best = summary.iloc[0]
        mlflow.log_params({"folds": FOLDS, "seed": SEED, "cv_best_config": best["config"]})
        mlflow.log_metrics(
            {
                "cv_best_macro_f1": best["cv_macro_f1_mean"],
                "cv_best_test_macro_f1": best["test_macro_f1"],
            }
        )
        mlflow.log_table(summary, "cv_summary.json")
        fig, ax = plt.subplots(figsize=(8, 4.5))
        y = np.arange(len(summary))[::-1]
        ax.barh(
            y + 0.2,
            summary["cv_macro_f1_mean"],
            0.4,
            xerr=summary["cv_macro_f1_std"],
            label=f"{FOLDS}-fold CV mean ± std (train)",
            color="#4c78a8",
        )
        ax.barh(y - 0.2, summary["test_macro_f1"], 0.4, label="Test set", color="#f58518")
        ax.set_yticks(y, summary["config"], fontsize=8)
        ax.set_xlabel("Macro-F1")
        ax.legend(fontsize=8, loc="lower right")
        fig.tight_layout()
        mlflow.log_figure(fig, "cv_vs_test.png")
        plt.close(fig)
    cv, test_f1 = best["cv_macro_f1_mean"], best["test_macro_f1"]
    print(f"\nCV pick: {best['config']} (cv={cv:.3f}, test={test_f1:.3f})")


if __name__ == "__main__":
    main()
