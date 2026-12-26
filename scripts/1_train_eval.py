import json
from pathlib import Path
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

RANDOM_STATE = 42


def eval_split(model: CatBoostClassifier, df: pd.DataFrame) -> dict:
    X = df.drop(columns=["target", "sex"])
    y_true = df["target"].astype(str)
    sex = df["sex"].astype(str)
    y_pred = model.predict(X).ravel().astype(str)

    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_bad": float(precision_score(y_true, y_pred, pos_label="bad", zero_division=0)),
        "recall_bad": float(recall_score(y_true, y_pred, pos_label="bad", zero_division=0)),
        "f1_bad": float(f1_score(y_true, y_pred, pos_label="bad", zero_division=0)),
        "fairness_by_sex": {},
    }

    for group in ["male", "female"]:
        mask = sex == group
        metrics["fairness_by_sex"][group] = {
            "samples": int(mask.sum()),
            "precision_bad": float(
                precision_score(y_true[mask], y_pred[mask], pos_label="bad", zero_division=0)
            ),
            "recall_bad": float(
                recall_score(y_true[mask], y_pred[mask], pos_label="bad", zero_division=0)
            ),
            "f1_bad": float(
                f1_score(y_true[mask], y_pred[mask], pos_label="bad", zero_division=0)
            ),
        }

    f1_male = metrics["fairness_by_sex"]["male"]["f1_bad"]
    f1_female = metrics["fairness_by_sex"]["female"]["f1_bad"]
    metrics["f1_gap_sex"] = float(abs(f1_male - f1_female))
    return metrics


def print_report(report: dict) -> None:
    print(f"Model: {report['model_version']} | best_iteration: {report['best_iteration']}")
    print(f"{'split':<10} {'acc':>6} {'prec':>6} {'rec':>6} {'f1_bad':>7} {'gap_sex':>8}")
    print("-" * 50)
    for split in ("reference", "drifted"):
        m = report[split]
        print(
            f"{split:<10} "
            f"{m['accuracy']:>6.4f} "
            f"{m['precision_bad']:>6.4f} "
            f"{m['recall_bad']:>6.4f} "
            f"{m['f1_bad']:>7.4f} "
            f"{m['f1_gap_sex']:>8.4f}"
        )
        for group, gm in m["fairness_by_sex"].items():
            print(
                f"  - {group:<7} (n={gm['samples']:<3}): "
                f"prec={gm['precision_bad']:.4f}, rec={gm['recall_bad']:.4f}, f1={gm['f1_bad']:.4f}"
            )


def main(data_dir: str = "data/processed", out_dir: str = "artifacts") -> None:
    data_path = Path(data_dir)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_parquet(data_path / "train.parquet")
    val_df = pd.read_parquet(data_path / "val.parquet")
    ref_df = pd.read_parquet(data_path / "reference.parquet")
    drift_df = pd.read_parquet(data_path / "drifted.parquet")

    X_train, y_train = train_df.drop(columns=["target", "sex"]), train_df["target"]
    X_val, y_val = val_df.drop(columns=["target", "sex"]), val_df["target"]

    cat_features = X_train.select_dtypes(include=["category", "object", "string"]).columns.tolist()

    model = CatBoostClassifier(
        iterations=500,
        learning_rate=0.05,
        depth=6,
        loss_function="Logloss",
        eval_metric="F1",
        random_seed=RANDOM_STATE,
        verbose=False,
    )
    model.fit(
        X_train,
        y_train,
        cat_features=cat_features,
        eval_set=(X_val, y_val),
        early_stopping_rounds=50,
        verbose=False,
    )
    model.save_model(out_path / "catboost_credit.cbm")

    report = {
        "model_version": "catboost_v1",
        "best_iteration": int(model.best_iteration_),
        "reference": eval_split(model, ref_df),
        "drifted": eval_split(model, drift_df),
    }
    metrics_file = out_path / "metrics.json"
    metrics_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Метрики сохранены в {metrics_file}\n")
    print_report(report)


if __name__ == "__main__":
    main()