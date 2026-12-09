"""Tune the TF-IDF + logistic regression model with 5-fold cross-validated grid search.

Every candidate is scored on the training split only, so the held-out test set is used once,
for the final report of the CV winner. Each candidate is logged as a nested MLflow run in the
`medlabel-tuning` experiment; the winner is refit on all training data, saved as
models/medlabel_v3.joblib and registered as the new `champion`.
"""
import json
import os

import joblib
import matplotlib
import mlflow
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

from src.train import DATA_DIR, LABELS, MODEL_DIR, REGISTERED_MODEL, confusion_figure, make_text

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

EXPERIMENT = "medlabel-tuning"
VERSION = "v3"
FOLDS = 5
SEED = 42
GRID = {
    "tfidf__ngram_range": [(1, 1), (1, 2)],
    "tfidf__min_df": [1, 2, 5],
    "tfidf__max_df": [0.5, 1.0],
    "tfidf__stop_words": [None, "english"],
    "clf__C": [0.3, 1.0, 3.0, 10.0],
}


def build_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(sublinear_tf=True)),
            (
                "clf",
                LogisticRegression(class_weight="balanced", max_iter=2000, random_state=SEED),
            ),
        ]
    )


def short(params: dict) -> dict:
    """Grid params without the step prefix, as strings for MLflow."""
    return {k.split("__", 1)[1]: str(v) for k, v in params.items()}


def main():
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    X_train, X_test = make_text(train), make_text(test)
    y_train, y_test = train["label"], test["label"]

    search = GridSearchCV(
        build_pipeline(),
        GRID,
        scoring={"macro_f1": "f1_macro", "accuracy": "accuracy"},
        refit="macro_f1",
        cv=StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED),
        n_jobs=-1,
    )

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name="logreg_grid_search") as parent:
        mlflow.set_tags({"stage": "tuning", "model_family": "logreg"})
        mlflow.log_params(
            {
                "folds": FOLDS,
                "seed": SEED,
                "candidates": int(np.prod([len(v) for v in GRID.values()])),
                **{f"grid_{k.split('__', 1)[1]}": str(v) for k, v in GRID.items()},
            }
        )
        search.fit(X_train, y_train)

        results = pd.DataFrame(search.cv_results_).sort_values("rank_test_macro_f1")
        for _, row in results.iterrows():
            with mlflow.start_run(run_name=f"cv_rank_{row['rank_test_macro_f1']}", nested=True):
                mlflow.set_tags({"stage": "tuning", "model_family": "logreg"})
                mlflow.log_params(short(row["params"]))
                mlflow.log_metrics(
                    {
                        "cv_macro_f1_mean": row["mean_test_macro_f1"],
                        "cv_macro_f1_std": row["std_test_macro_f1"],
                        "cv_accuracy_mean": row["mean_test_accuracy"],
                        "cv_rank": int(row["rank_test_macro_f1"]),
                    }
                )

        best = search.best_estimator_
        preds = best.predict(X_test)
        per_class = f1_score(y_test, preds, labels=LABELS, average=None, zero_division=0)
        best_idx = search.best_index_
        metrics = {
            "cv_macro_f1_mean": float(search.cv_results_["mean_test_macro_f1"][best_idx]),
            "cv_macro_f1_std": float(search.cv_results_["std_test_macro_f1"][best_idx]),
            "macro_f1": f1_score(y_test, preds, average="macro", zero_division=0),
            "accuracy": accuracy_score(y_test, preds),
            **{f"f1_{lbl}": float(s) for lbl, s in zip(LABELS, per_class)},
        }
        mlflow.log_params({f"best_{k}": v for k, v in short(search.best_params_).items()})
        mlflow.log_metrics(metrics)
        table = results[
            ["params", "mean_test_macro_f1", "std_test_macro_f1", "rank_test_macro_f1"]
        ].assign(params=lambda d: d["params"].map(lambda p: json.dumps(short(p))))
        mlflow.log_table(table, "cv_results.json")
        mlflow.log_text(
            classification_report(y_test, preds, labels=LABELS, zero_division=0),
            "classification_report.txt",
        )
        fig = confusion_figure(y_test, preds, "CV-tuned logreg (test set)")
        mlflow.log_figure(fig, "confusion_matrix.png")
        plt.close(fig)

        top = results.head(15).iloc[::-1]
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.barh(
            range(len(top)),
            top["mean_test_macro_f1"],
            xerr=top["std_test_macro_f1"],
            color="#4c78a8",
        )
        ax.set_yticks(
            range(len(top)),
            [", ".join(f"{k}={v}" for k, v in short(p).items()) for p in top["params"]],
            fontsize=6,
        )
        ax.set_xlabel(f"{FOLDS}-fold CV macro-F1 (mean ± std, training split)")
        ax.set_title("Top 15 of the grid", fontsize=9)
        fig.tight_layout()
        mlflow.log_figure(fig, "cv_top15.png")
        plt.close(fig)

        model_info = mlflow.sklearn.log_model(
            best,
            name="model",
            signature=infer_signature(np.array(X_test[:5]), preds[:5]),
            serialization_format="cloudpickle",
        )

    MODEL_DIR.mkdir(exist_ok=True)
    model_path = MODEL_DIR / f"medlabel_{VERSION}.joblib"
    joblib.dump(best, model_path)

    version = mlflow.register_model(model_info.model_uri, REGISTERED_MODEL)
    client = MlflowClient()
    client.set_registered_model_alias(REGISTERED_MODEL, "champion", version.version)
    client.set_model_version_tag(REGISTERED_MODEL, version.version, "artifact", str(model_path))

    summary = {
        **metrics,
        "config": "logreg_cv_tuned",
        "best_params": short(search.best_params_),
        "run_id": parent.info.run_id,
        "registered_version": int(version.version),
    }
    (MODEL_DIR / f"medlabel_{VERSION}_metrics.json").write_text(json.dumps(summary, indent=2))
    print(f"CV best: {summary['best_params']}")
    print(
        f"cv_macro_f1={metrics['cv_macro_f1_mean']:.3f} ± {metrics['cv_macro_f1_std']:.3f}"
        f"  test_macro_f1={metrics['macro_f1']:.3f} -> {model_path}"
    )
    print(f"Registered {REGISTERED_MODEL} v{version.version} with alias 'champion'")


if __name__ == "__main__":
    main()
