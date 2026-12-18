
import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    auc,
    precision_recall_curve,
    average_precision_score
)

from src.preprocessing import (
    load_hr_dataset,
    clean_hr_dataset
)

from src.feature_engineering import create_hr_features


DATA_PATH = (
    "data/raw/"
    "WA_Fn-UseC_-HR-Employee-Attrition.csv"
)

MODEL_DIR = "models"
REPORT_DIR = "reports"

os.makedirs(REPORT_DIR, exist_ok=True)


def prepare_test_data():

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

    _, X_test, _, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    return X_test, y_test


def evaluate_all_models():

    X_test, y_test = prepare_test_data()

    model_names = [
        "logistic_regression",
        "decision_tree",
        "random_forest",
        "svm"
    ]

    comparison = []

    # ROC curves
    plt.figure(figsize=(9, 7))

    # Precision-recall curves
    plt.figure(figsize=(9, 7))

    for model_name in model_names:

        model_path = os.path.join(
            MODEL_DIR,
            model_name + ".joblib"
        )

        model = joblib.load(model_path)

        predictions = model.predict(X_test)
        probabilities = model.predict_proba(X_test)[:, 1]

        print("\n" + "=" * 55)
        print(model_name.upper())
        print("=" * 55)

        # Classification report
        report = classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=[
                "No Attrition",
                "Attrition"
            ],
            zero_division=0
        )

        print(report)

        report_path = os.path.join(
            REPORT_DIR,
            model_name + "_classification_report.txt"
        )

        with open(report_path, "w") as file:
            file.write(report)

        # Confusion matrix
        cm = confusion_matrix(
            y_test,
            predictions,
            labels=[0, 1]
        )

        display = ConfusionMatrixDisplay(
            confusion_matrix=cm,
            display_labels=[
                "No Attrition",
                "Attrition"
            ]
        )

        fig, ax = plt.subplots(figsize=(7, 6))

        display.plot(
            ax=ax,
            cmap="Blues",
            values_format="d"
        )

        ax.set_title(
            model_name.replace("_", " ").title()
        )

        fig.tight_layout()

        fig.savefig(
            os.path.join(
                REPORT_DIR,
                model_name + "_confusion_matrix.png"
            ),
            dpi=300
        )

        plt.close(fig)

        # ROC curve
        fpr, tpr, _ = roc_curve(
            y_test,
            probabilities
        )

        roc_auc = auc(fpr, tpr)

        plt.figure(1)

        plt.plot(
            fpr,
            tpr,
            label=f"{model_name}: AUC={roc_auc:.3f}"
        )

        # Precision-recall curve
        precision, recall, _ = precision_recall_curve(
            y_test,
            probabilities
        )

        ap = average_precision_score(
            y_test,
            probabilities
        )

        plt.figure(2)

        plt.plot(
            recall,
            precision,
            label=f"{model_name}: AP={ap:.3f}"
        )

        comparison.append({
            "Model": model_name,
            "ROC_AUC": roc_auc,
            "Average_Precision": ap
        })

    # Finish ROC plot
    plt.figure(1)

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random classifier"
    )

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve Comparison")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        os.path.join(
            REPORT_DIR,
            "roc_curve_comparison.png"
        ),
        dpi=300
    )

    plt.close()

    # Finish precision-recall plot
    plt.figure(2)

    plt.axhline(
        y=y_test.mean(),
        linestyle="--",
        label="Positive class prevalence"
    )

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve Comparison")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        os.path.join(
            REPORT_DIR,
            "precision_recall_comparison.png"
        ),
        dpi=300
    )

    plt.close()

    comparison_df = pd.DataFrame(comparison)

    comparison_df.to_csv(
        os.path.join(
            REPORT_DIR,
            "detailed_model_comparison.csv"
        ),
        index=False
    )

    print("\nDETAILED MODEL COMPARISON")
    print(comparison_df.to_string(index=False))

    print("\nEvaluation completed successfully!")


if __name__ == "__main__":
    evaluate_all_models()
