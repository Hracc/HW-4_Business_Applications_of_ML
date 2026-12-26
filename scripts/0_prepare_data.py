from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42


def main(out_dir: str = "data/processed") -> None:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    credit = fetch_openml(data_id=31, as_frame=True)
    df = credit.frame.copy()

    df["sex"] = np.where(
        df["personal_status"].astype(str).str.startswith("male"),
        "male",
        "female",
    )
    df["sex"] = df["sex"].astype("category")

    target = df["class"].astype(str)
    sex = df["sex"].astype(str)
    X = df.drop(columns=["class", "sex", "personal_status"])

    X_train_full, X_test, y_train_full, y_test, sex_train_full, sex_test = train_test_split(
        X, target, sex, test_size=0.2, random_state=RANDOM_STATE, stratify=target
    )
    X_train, X_val, y_train, y_val, sex_train, sex_val = train_test_split(
        X_train_full,
        y_train_full,
        sex_train_full,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y_train_full,
    )

    test_df = X_test.copy()
    test_df["target"] = y_test.values
    test_df["sex"] = sex_test.values

    good_sample = test_df[test_df["target"] == "good"].sample(n=100, random_state=RANDOM_STATE)
    bad_sample = test_df[test_df["target"] == "bad"].sample(
        n=100, replace=True, random_state=RANDOM_STATE
    )
    drift_df = (
        pd.concat([good_sample, bad_sample])
        .sample(frac=1, random_state=RANDOM_STATE)
        .reset_index(drop=True)
    )
    drift_df["age"] = drift_df["age"] + 5

    train_out = X_train.copy()
    train_out["target"] = y_train.values
    train_out["sex"] = sex_train.values

    val_out = X_val.copy()
    val_out["target"] = y_val.values
    val_out["sex"] = sex_val.values

    train_out.to_parquet(out_path / "train.parquet", index=False)
    val_out.to_parquet(out_path / "val.parquet", index=False)
    test_df.to_parquet(out_path / "reference.parquet", index=False)
    drift_df.to_parquet(out_path / "drifted.parquet", index=False)

    print(f"Сохранено в {out_path.resolve()}")


if __name__ == "__main__":
    main()