
import os
import joblib
import pandas as pd

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_validate
)

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder
)
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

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

MODEL_DIR = "models"

os.makedirs(MODEL_DIR, exist_ok=True)


def prepare_data():

    df = load_hr_dataset(DATA_PATH)

    df = clean_hr_dataset(df)

    df = create_hr_features(df)

    # Exclude sensitive demographic attributes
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


def build_preprocessor(X):

    numerical_columns = X.select_dtypes(
        include=["int64", "float64"]
    ).columns.tolist()

    categorical_columns = X.select_dtypes(
        include=["object","str"]
    ).columns.tolist()

    numerical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median")
            ),
            (
                "scaler",
                StandardScaler()
            )
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="most_frequent")
            ),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore")
            )
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numerical",
                numerical_pipeline,
                numerical_columns
            ),
            (
                "categorical",
                categorical_pipeline,
                categorical_columns
            )
        ]
    )

    return preprocessor


def evaluate_model(model, X_test, y_test):

    predictions = model.predict(X_test)

    probabilities = model.predict_proba(X_test)[:, 1]

    return {
        "Accuracy": accuracy_score(
            y_test, predictions
        ),

        "Precision": precision_score(
            y_test,
            predictions,
            zero_division=0
        ),

        "Recall": recall_score(
            y_test,
            predictions,
            zero_division=0
        ),

        "F1 Score": f1_score(
            y_test,
            predictions,
            zero_division=0
        ),

        "ROC AUC": roc_auc_score(
            y_test,
            probabilities
        )
    }


def train_models():

    X, y = prepare_data()

    X_train, X_test, y_train, y_test = (
        train_test_split(
            X,
            y,
            test_size=0.20,
            random_state=42,
            stratify=y
        )
    )

    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))

    preprocessor = build_preprocessor(X)

    algorithms = {

        "Logistic Regression":
            LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                random_state=42
            ),

        "Decision Tree":
            DecisionTreeClassifier(
                class_weight="balanced",
                max_depth=6,
                min_samples_leaf=5,
                random_state=42
            ),

        "Random Forest":
            RandomForestClassifier(
                n_estimators=300,
                class_weight="balanced",
                max_depth=10,
                min_samples_leaf=3,
                random_state=42,
                n_jobs=-1
            ),

        "SVM":
            SVC(
                kernel="rbf",
                C=1.0,
                probability=True,
                class_weight="balanced",
                random_state=42
            )
    }

    results = []

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    for name, algorithm in algorithms.items():

        print("\nTraining:", name)

        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("classifier", algorithm)
            ]
        )

        # Cross-validation uses training data only
        cv_scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring={
                "accuracy": "accuracy",
                "precision": "precision",
                "recall": "recall",
                "f1": "f1",
                "roc_auc": "roc_auc"
            },
            n_jobs=-1
        )

        pipeline.fit(X_train, y_train)

        metrics = evaluate_model(
            pipeline,
            X_test,
            y_test
        )

        result = {
            "Model": name,
            **metrics,
            "CV Recall Mean": cv_scores[
                "test_recall"
            ].mean(),
            "CV F1 Mean": cv_scores[
                "test_f1"
            ].mean(),
            "CV ROC AUC Mean": cv_scores[
                "test_roc_auc"
            ].mean()
        }

        results.append(result)

        # Save each trained model
        filename = (
            name.lower()
            .replace(" ", "_")
            + ".joblib"
        )

        joblib.dump(
            pipeline,
            os.path.join(MODEL_DIR, filename)
        )

        print("Saved:", filename)

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        "reports/model_comparison.csv",
        index=False
    )

    print("\nMODEL COMPARISON")
    print(
        results_df.to_string(index=False)
    )

    return results_df


if __name__ == "__main__":

    os.makedirs("reports", exist_ok=True)

    train_models()
