
import os
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split

from src.preprocessing import (
    load_hr_dataset,
    clean_hr_dataset
)

from src.feature_engineering import (
    create_hr_features
)


DATA_PATH = (
    "data/raw/"
    "WA_Fn-UseC_-HR-Employee-Attrition.csv"
)

MODEL_PATH = "models/calibrated_svm.joblib"

REPORT_DIR = "reports"

os.makedirs(REPORT_DIR, exist_ok=True)


def classify_attrition_risk(probability):
    """
    Assign a provisional risk category.

    Thresholds are for demonstration only.
    They require validation before real-world use.
    """

    if not 0 <= probability <= 1:
        raise ValueError(
            "Probability must be between 0 and 1."
        )

    if probability < 0.30:
        return "Low Risk"

    elif probability < 0.60:
        return "Medium Risk"

    return "High Risk"


def prepare_data():

    df = load_hr_dataset(DATA_PATH)

    df = clean_hr_dataset(df)

    df = create_hr_features(df)

    excluded_columns = [
        "Attrition",
        "Age",
        "Gender",
        "MaritalStatus"
    ]

    X = df.drop(
        columns=excluded_columns,
        errors="ignore"
    )

    y = df["Attrition"]

    return X, y


def generate_predictions():

    print("\nLOADING CALIBRATED SVM MODEL")

    model = joblib.load(MODEL_PATH)

    print("Model loaded:", type(model).__name__)

    print("\nPREPARING DATA")

    X, y = prepare_data()

    # Reproduce the original training/test split.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    print("\nTraining records:", len(X_train))
    print("Testing records:", len(X_test))

    # Verify input features and their order.
    expected_features = list(model.feature_names_in_)

    missing_features = [
        feature
        for feature in expected_features
        if feature not in X_test.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing model input features: {missing_features}"
        )

    X_test = X_test[expected_features]

    print(
        "\nVerified model input features:",
        len(expected_features)
    )

    # Generate calibrated probability estimates.
    probabilities = model.predict_proba(X_test)

    class_index = list(model.classes_).index(1)

    attrition_probabilities = probabilities[:, class_index]

    if not np.isfinite(attrition_probabilities).all():
        raise ValueError(
            "Invalid probability values detected."
        )

    if (
        (attrition_probabilities < 0).any()
        or (attrition_probabilities > 1).any()
    ):
        raise ValueError(
            "Predicted probabilities must be between 0 and 1."
        )

    # Assign provisional risk categories.
    risk_categories = [
        classify_attrition_risk(float(probability))
        for probability in attrition_probabilities
    ]

    # These are anonymous test-record references,
    # not actual employee identification numbers.
    risk_df = pd.DataFrame({

        "Test_Record_ID": [
            f"TEST_RECORD_{i:03d}"
            for i in range(1, len(X_test) + 1)
        ],

        "Attrition_Probability_Percent": np.round(
            attrition_probabilities * 100,
            2
        ),

        "Risk_Category": risk_categories,

        "Actual_Attrition": y_test.to_numpy()

    })

    output_path = os.path.join(
        REPORT_DIR,
        "attrition_risk_predictions.csv"
    )

    risk_df.to_csv(
        output_path,
        index=False
    )

    print("\nACTUAL MODEL-BASED RISK PREDICTIONS")
    print("----------------------------------")

    print(risk_df.head(15).to_string(index=False))

    print("\nTOTAL TEST RECORDS:", len(risk_df))

    print("\nRISK CATEGORY SUMMARY")
    print("---------------------")

    summary = (
        risk_df["Risk_Category"]
        .value_counts()
        .reindex(
            ["Low Risk", "Medium Risk", "High Risk"],
            fill_value=0
        )
    )

    for category, count in summary.items():

        percentage = count / len(risk_df) * 100

        print(
            f"{category}: {count} "
            f"({percentage:.2f}%)"
        )

    print("\nACTUAL ATTRITION DISTRIBUTION")
    print("-----------------------------")

    print(
        risk_df["Actual_Attrition"]
        .map({
            0: "No Attrition",
            1: "Attrition"
        })
        .value_counts()
        .to_string()
    )

    print("\nSaved predictions to:", output_path)

    return risk_df


if __name__ == "__main__":

    generate_predictions()
