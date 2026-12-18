
import os
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_predict
)

from sklearn.calibration import CalibratedClassifierCV

from sklearn.metrics import (
    brier_score_loss,
    log_loss,
    roc_auc_score,
    average_precision_score
)

from src.preprocessing import load_hr_dataset, clean_hr_dataset
from src.feature_engineering import create_hr_features


DATA_PATH = "data/raw/WA_Fn-UseC_-HR-Employee-Attrition.csv"

SVM_PATH = "models/tuned_svm.joblib"

OUTPUT_PATH = "models/calibrated_svm.joblib"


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


def calibrate_svm():

    if not os.path.exists(SVM_PATH):
        raise FileNotFoundError(
            "Tuned SVM model not found. "
            "Run model_optimization.py first."
        )

    X_train, y_train = prepare_training_data()

    base_model = joblib.load(SVM_PATH)

    # Inner cross-validation calibrates the SVM.
    calibration_cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    calibrated_model = CalibratedClassifierCV(
        estimator=base_model,
        method="sigmoid",
        cv=calibration_cv,
        ensemble=True
    )

    # Outer cross-validation generates predictions
    # for records not used to train their corresponding model.
    evaluation_cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=123
    )

    print("\nGenerating out-of-fold calibrated predictions...")

    probabilities = cross_val_predict(
        calibrated_model,
        X_train,
        y_train,
        cv=evaluation_cv,
        method="predict_proba",
        n_jobs=1
    )[:, 1]

    # Evaluate probability quality.
    brier = brier_score_loss(y_train, probabilities)
    loss = log_loss(y_train, probabilities)

    roc = roc_auc_score(y_train, probabilities)

    ap = average_precision_score(
        y_train,
        probabilities
    )

    print("\nCALIBRATION EVALUATION")
    print("----------------------")
    print("Brier Score:", round(brier, 4))
    print("Log Loss:", round(loss, 4))
    print("ROC-AUC:", round(roc, 4))
    print("Average Precision:", round(ap, 4))

    # Save out-of-fold predictions.
    prediction_df = pd.DataFrame({
        "Actual_Attrition": y_train.to_numpy(),
        "Calibrated_Probability": probabilities
    })

    prediction_df.to_csv(
        "reports/calibrated_svm_oof_predictions.csv",
        index=False
    )

    # Fit final calibrated model on all training data.
    print("\nFitting final calibrated SVM...")

    calibrated_model.fit(X_train, y_train)

    os.makedirs("models", exist_ok=True)

    joblib.dump(
        calibrated_model,
        OUTPUT_PATH
    )

    print("\nSaved calibrated model:", OUTPUT_PATH)
    print("Calibration completed successfully.")


if __name__ == "__main__":
    os.makedirs("reports", exist_ok=True)
    calibrate_svm()
