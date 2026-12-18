
import os
import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    GridSearchCV,
    cross_validate
)

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    make_scorer,
    recall_score,
    f1_score
)

from src.preprocessing import load_hr_dataset, clean_hr_dataset
from src.feature_engineering import create_hr_features


DATA_PATH = "data/raw/WA_Fn-UseC_-HR-Employee-Attrition.csv"

MODEL_DIR = "models"
REPORT_DIR = "reports"

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)


def prepare_training_data():

    df = load_hr_dataset(DATA_PATH)
    df = clean_hr_dataset(df)
    df = create_hr_features(df)

    columns_to_exclude = [
        "Attrition",
        "Age",
        "Gender",
        "MaritalStatus"
    ]

    X = df.drop(columns=columns_to_exclude, errors="ignore")
    y = df["Attrition"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    return X_train, y_train


def build_preprocessor(X):

    numeric_columns = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_columns = X.select_dtypes(
        include=["object", "category", "str"]
    ).columns.tolist()

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_columns),
        ("categorical", categorical_pipeline, categorical_columns)
    ])

    return preprocessor


def optimize_models():

    X_train, y_train = prepare_training_data()

    print("\nTraining records:", len(X_train))
    print("Attrition cases:", int(y_train.sum()))
    print("Non-attrition cases:", int((y_train == 0).sum()))

    preprocessor = build_preprocessor(X_train)

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    scoring = {
        "average_precision": "average_precision",
        "roc_auc": "roc_auc",
        "recall": make_scorer(recall_score, zero_division=0),
        "f1": make_scorer(f1_score, zero_division=0)
    }

    # 1. Dummy baseline
    dummy_pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", DummyClassifier(strategy="most_frequent"))
    ])

    dummy_results = cross_validate(
        dummy_pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        n_jobs=-1
    )

    results = []

    results.append({
        "Model": "Dummy Classifier",
        "CV_Average_Precision_Mean":
            dummy_results["test_average_precision"].mean(),
        "CV_ROC_AUC_Mean":
            dummy_results["test_roc_auc"].mean(),
        "CV_Recall_Mean":
            dummy_results["test_recall"].mean(),
        "CV_F1_Mean":
            dummy_results["test_f1"].mean()
    })

    print("\nDummy Classifier results recorded.")

    # 2. Logistic Regression
    logistic_pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(
            max_iter=3000,
            random_state=42
        ))
    ])

    logistic_parameters = {
        "classifier__C": [0.01, 0.1, 1, 10],
        "classifier__class_weight": [None, "balanced"]
    }

    logistic_search = GridSearchCV(
        estimator=logistic_pipeline,
        param_grid=logistic_parameters,
        scoring=scoring,
        refit="average_precision",
        cv=cv,
        n_jobs=-1,
        verbose=1
    )

    print("\nTuning Logistic Regression...")
    logistic_search.fit(X_train, y_train)

    joblib.dump(
        logistic_search.best_estimator_,
        os.path.join(MODEL_DIR, "tuned_logistic_regression.joblib")
    )

    results.append({
        "Model": "Tuned Logistic Regression",
        "CV_Average_Precision_Mean":
            logistic_search.cv_results_[
                "mean_test_average_precision"
            ][logistic_search.best_index_],
        "CV_ROC_AUC_Mean":
            logistic_search.cv_results_[
                "mean_test_roc_auc"
            ][logistic_search.best_index_],
        "CV_Recall_Mean":
            logistic_search.cv_results_[
                "mean_test_recall"
            ][logistic_search.best_index_],
        "CV_F1_Mean":
            logistic_search.cv_results_[
                "mean_test_f1"
            ][logistic_search.best_index_]
    })

    print("\nBest Logistic Regression parameters:")
    print(logistic_search.best_params_)

    # 3. Support Vector Machine
    svm_pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", SVC(
            kernel="rbf",
            random_state=42
        ))
    ])

    svm_parameters = {
        "classifier__C": [0.1, 1, 10],
        "classifier__gamma": ["scale", "auto"],
        "classifier__class_weight": [None, "balanced"]
    }

    svm_search = GridSearchCV(
        estimator=svm_pipeline,
        param_grid=svm_parameters,
        scoring=scoring,
        refit="average_precision",
        cv=cv,
        n_jobs=-1,
        verbose=1
    )

    print("\nTuning SVM...")
    svm_search.fit(X_train, y_train)

    joblib.dump(
        svm_search.best_estimator_,
        os.path.join(MODEL_DIR, "tuned_svm.joblib")
    )

    results.append({
        "Model": "Tuned SVM",
        "CV_Average_Precision_Mean":
            svm_search.cv_results_[
                "mean_test_average_precision"
            ][svm_search.best_index_],
        "CV_ROC_AUC_Mean":
            svm_search.cv_results_[
                "mean_test_roc_auc"
            ][svm_search.best_index_],
        "CV_Recall_Mean":
            svm_search.cv_results_[
                "mean_test_recall"
            ][svm_search.best_index_],
        "CV_F1_Mean":
            svm_search.cv_results_[
                "mean_test_f1"
            ][svm_search.best_index_]
    })

    print("\nBest SVM parameters:")
    print(svm_search.best_params_)

    # Save comparison
    results_df = pd.DataFrame(results)

    results_df.to_csv(
        os.path.join(REPORT_DIR, "optimization_comparison.csv"),
        index=False
    )

    print("\n========== OPTIMIZATION RESULTS ==========")
    print(results_df.to_string(index=False))

    print("\nOptimization completed successfully.")


if __name__ == "__main__":
    optimize_models()
