import joblib
import pandas as pd

from src.feature_engineering import create_hr_features

MODEL_PATH = "models/calibrated_svm.joblib"


def load_model():
    return joblib.load(MODEL_PATH)


def predict_attrition(employee_data):
    """
    Predict attrition only when all required HR model features are supplied.
    Survey-only records are not valid model inputs.
    """
    model = load_model()

    if isinstance(employee_data, dict):
        df = pd.DataFrame([employee_data])
    elif isinstance(employee_data, pd.DataFrame):
        df = employee_data.copy()
    else:
        raise TypeError("Input must be a dictionary or pandas DataFrame.")

    expected = list(model.feature_names_in_)

    missing_raw = [
        col for col in expected
        if col not in df.columns
        and col not in {
            "PromotionStagnationRatio",
            "SatisfactionTenureInteraction"
        }
    ]

    if missing_raw:
        raise ValueError(
            "Missing required HR features: " + ", ".join(missing_raw)
        )

    df = create_hr_features(df)

    missing = [col for col in expected if col not in df.columns]

    if missing:
        raise ValueError(
            "Missing engineered or required features: " + ", ".join(missing)
        )

    df = df[expected]

    probabilities = model.predict_proba(df)[0]
    prediction = int(model.predict(df)[0])

    return {
        "prediction": (
            "Predicted attrition class"
            if prediction == 1
            else "Predicted non-attrition class"
        ),
        "attrition_probability": float(probabilities[1]),
        "non_attrition_probability": float(probabilities[0])
    }