
import os
import joblib
import shap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split


# =====================================================
# 1. CONFIGURATION
# =====================================================

DATA_PATH = (
    "data/raw/WA_Fn-UseC_-HR-Employee-Attrition.csv"
)

MODEL_PATH = (
    "models/tuned_logistic_regression.joblib"
)

OUTPUT_DIR = "reports/shap"

RANDOM_STATE = 42

BACKGROUND_SIZE = 50
EXPLANATION_SIZE = 30
TOP_FEATURES = 15


# =====================================================
# 2. PREPARE DATASET
# =====================================================

def prepare_training_data():

    from src.preprocessing import (
        load_hr_dataset,
        clean_hr_dataset
    )

    from src.feature_engineering import (
        create_hr_features
    )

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
        random_state=RANDOM_STATE,
        stratify=y
    )

    return X_train, y_train


# =====================================================
# 3. TRANSFORM FEATURES
# =====================================================

def transform_features(model, X_train):

    preprocessor = model.named_steps["preprocessor"]

    classifier = model.named_steps["classifier"]

    # Transform the original dataset.
    transformed = preprocessor.transform(X_train)

    # Get encoded feature names.
    feature_names = (
        preprocessor.get_feature_names_out()
    )

    # Convert sparse matrix to dense if necessary.
    if hasattr(transformed, "toarray"):

        transformed = transformed.toarray()

    # Keep NumPy arrays for classifier prediction.
    X_transformed = np.asarray(
        transformed,
        dtype=float
    )

    # DataFrame is used only for SHAP visualization.
    X_transformed_df = pd.DataFrame(
        X_transformed,
        columns=feature_names,
        index=X_train.index
    )

    return (
        X_transformed,
        X_transformed_df,
        feature_names,
        classifier
    )


# =====================================================
# 4. CREATE SHAP EXPLAINER
# =====================================================

def calculate_shap_values(
    classifier,
    X_transformed,
    X_transformed_df
):

    background = X_transformed_df.sample(
        n=min(
            BACKGROUND_SIZE,
            len(X_transformed_df)
        ),
        random_state=RANDOM_STATE
    )

    X_explain = X_transformed_df.sample(
        n=min(
            EXPLANATION_SIZE,
            len(X_transformed_df)
        ),
        random_state=21
    )

    # Convert background to NumPy.
    background_array = background.to_numpy()

    # Predict using NumPy to avoid feature-name warnings.
    def predict_attrition(data):

        return classifier.predict_proba(
            np.asarray(data, dtype=float)
        )[:, 1]

    print("\nCreating SHAP explainer...")

    explainer = shap.Explainer(
        predict_attrition,
        background_array,
        algorithm="permutation",
        seed=RANDOM_STATE
    )

    max_evaluations = (
        2 * (X_transformed.shape[1] + 1) * 5
    )

    print("\nCalculating SHAP values...")

    shap_values = explainer(
        X_explain.to_numpy(),
        max_evals=max_evaluations
    )

    return shap_values, X_explain


# =====================================================
# 5. SAVE ENCODED FEATURE IMPORTANCE
# =====================================================

def save_encoded_feature_importance(
    shap_values,
    feature_names
):

    importance = np.abs(
        shap_values.values
    ).mean(axis=0)

    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Mean_Absolute_SHAP": importance
    })

    importance_df = importance_df.sort_values(
        by="Mean_Absolute_SHAP",
        ascending=False
    )

    importance_df.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "shap_feature_importance.csv"
        ),
        index=False
    )

    return importance_df


# =====================================================
# 6. GROUP ONE-HOT ENCODED FEATURES
# =====================================================

def group_feature_importance(importance_df):

    grouped_values = {}

    for _, row in importance_df.iterrows():

        feature_name = row["Feature"]

        value = row["Mean_Absolute_SHAP"]

        # Remove preprocessing prefixes.
        if "__" in feature_name:

            original_name = feature_name.split(
                "__",
                1
            )[1]

        else:

            original_name = feature_name

        # Combine encoded categories under original feature.
        if original_name not in grouped_values:

            grouped_values[original_name] = 0.0

        grouped_values[original_name] += value

    grouped_df = pd.DataFrame({
        "Original_Feature": list(
            grouped_values.keys()
        ),

        "Mean_Absolute_SHAP_Sum": list(
            grouped_values.values()
        )
    })

    grouped_df = grouped_df.sort_values(
        by="Mean_Absolute_SHAP_Sum",
        ascending=False
    )

    grouped_df.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "shap_grouped_feature_importance.csv"
        ),
        index=False
    )

    return grouped_df


# =====================================================
# 7. GENERATE SHAP VISUALIZATIONS
# =====================================================

def generate_visualizations(
    shap_values,
    X_explain
):

    # Bar plot.
    shap.plots.bar(
        shap_values,
        max_display=TOP_FEATURES,
        show=False
    )

    plt.title(
        "Global SHAP Feature Importance"
    )

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            "shap_bar.png"
        ),
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # Beeswarm plot.
    shap.plots.beeswarm(
        shap_values,
        max_display=TOP_FEATURES,
        show=False
    )

    plt.title(
        "SHAP Feature Impact Distribution"
    )

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            "shap_beeswarm.png"
        ),
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # Individual waterfall plot.
    shap.plots.waterfall(
        shap_values[0],
        max_display=TOP_FEATURES,
        show=False
    )

    plt.title(
        "Individual Employee Attrition Explanation"
    )

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            "shap_waterfall.png"
        ),
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # Save individual employee SHAP values.
    individual_df = pd.DataFrame({
        "Feature": X_explain.columns,
        "Feature_Value": X_explain.iloc[0].values,
        "SHAP_Contribution": shap_values.values[0]
    })

    individual_df["Absolute_Contribution"] = (
        individual_df["SHAP_Contribution"].abs()
    )

    individual_df = individual_df.sort_values(
        by="Absolute_Contribution",
        ascending=False
    )

    individual_df.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "individual_employee_explanation.csv"
        ),
        index=False
    )


# =====================================================
# 8. MAIN EXECUTION
# =====================================================

def explain_model():

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    if not os.path.exists(MODEL_PATH):

        raise FileNotFoundError(
            "Tuned Logistic Regression model not found. "
            "Run model_optimization.py first."
        )

    print("\nLoading training dataset...")

    X_train, y_train = prepare_training_data()

    print("\nLoading trained model...")

    model = joblib.load(MODEL_PATH)

    print("\nTransforming features...")

    (
        X_transformed,
        X_transformed_df,
        feature_names,
        classifier
    ) = transform_features(
        model,
        X_train
    )

    print(
        "\nNumber of transformed features:",
        len(feature_names)
    )

    print("\nPreparing SHAP explanations...")

    shap_values, X_explain = calculate_shap_values(
        classifier,
        X_transformed,
        X_transformed_df
    )

    print("\nCalculating global feature importance...")

    importance_df = save_encoded_feature_importance(
        shap_values,
        feature_names
    )

    print("\nTOP 15 ENCODED FEATURES")

    print(
        importance_df.head(15).to_string(index=False)
    )

    print("\nGrouping original features...")

    grouped_df = group_feature_importance(
        importance_df
    )

    print("\nTOP 15 ORIGINAL FEATURES")

    print(
        grouped_df.head(15).to_string(index=False)
    )

    print("\nGenerating SHAP visualizations...")

    generate_visualizations(
        shap_values,
        X_explain
    )

    print("\n====================================")
    print("SHAP ANALYSIS COMPLETED SUCCESSFULLY")
    print("====================================")

    print("\nGenerated files:")

    print(
        "1. shap_feature_importance.csv"
    )

    print(
        "2. shap_grouped_feature_importance.csv"
    )

    print(
        "3. shap_bar.png"
    )

    print(
        "4. shap_beeswarm.png"
    )

    print(
        "5. shap_waterfall.png"
    )

    print(
        "6. individual_employee_explanation.csv"
    )

    print("\nOutput directory:", OUTPUT_DIR)


if __name__ == "__main__":

    explain_model()
