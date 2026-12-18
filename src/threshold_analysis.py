
import os
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_predict
)

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    average_precision_score
)

from src.preprocessing import load_hr_dataset, clean_hr_dataset
from src.feature_engineering import create_hr_features


DATA_PATH = "data/raw/WA_Fn-UseC_-HR-Employee-Attrition.csv"

MODEL_PATHS = {
    "Logistic Regression":
        "models/tuned_logistic_regression.joblib",

    "SVM":
        "models/tuned_svm.joblib"
}


def prepare_training_data():

    df = load_hr_dataset(DATA_PATH)
    df = clean_hr_dataset(df)
    df = create_hr_features(df)

    X = df.drop(
        columns=[
            "Attrition",
            "Age",
            "Gender",
            "MaritalStatus"
        ],
        errors="ignore"
    )

    y = df["Attrition"]

    X_train, _, y_train, _ = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    return X_train, y_train


def analyze_thresholds():

    X_train, y_train = prepare_training_data()

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    thresholds = np.arange(0.10, 0.81, 0.05)

    all_results = []

    for model_name, model_path in MODEL_PATHS.items():

        print("\nAnalyzing:", model_name)

        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Model not found: {model_path}. "
                "Run model_optimization.py first."
            )

        model = joblib.load(model_path)

        if hasattr(model, "predict_proba"):

            scores = cross_val_predict(
                model,
                X_train,
                y_train,
                cv=cv,
                method="predict_proba",
                n_jobs=-1
            )[:, 1]

        elif hasattr(model, "decision_function"):

            scores = cross_val_predict(
                model,
                X_train,
                y_train,
                cv=cv,
                method="decision_function",
                n_jobs=-1
            )

        else:
            raise ValueError(
                "Model does not provide probability or decision scores."
            )

        # Decision scores are not probabilities.
        # Thresholds for SVM are relative decision boundaries.
        for threshold in thresholds:

            predictions = (
                scores >= threshold
            ).astype(int)

            precision = precision_score(
                y_train,
                predictions,
                zero_division=0
            )

            recall = recall_score(
                y_train,
                predictions,
                zero_division=0
            )

            f1 = f1_score(
                y_train,
                predictions,
                zero_division=0
            )

            all_results.append({
                "Model": model_name,
                "Threshold": round(float(threshold), 2),
                "Precision": precision,
                "Recall": recall,
                "F1": f1,
                "Average_Precision": average_precision_score(
                    y_train,
                    scores
                )
            })

    results_df = pd.DataFrame(all_results)

    os.makedirs("reports", exist_ok=True)

    results_df.to_csv(
        "reports/threshold_comparison.csv",
        index=False
    )

    print("\nTHRESHOLD COMPARISON")
    print(results_df.to_string(index=False))

    print("\nSaved: reports/threshold_comparison.csv")


if __name__ == "__main__":
    analyze_thresholds()
