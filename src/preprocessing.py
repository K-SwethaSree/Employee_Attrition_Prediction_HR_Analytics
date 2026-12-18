
import pandas as pd


def load_hr_dataset(file_path):
    """Load and validate the historical HR dataset."""

    df = pd.read_csv(file_path)

    if "Attrition" not in df.columns:
        raise ValueError("Attrition target column is missing.")

    print("Dataset shape:", df.shape)
    print("\nMissing values:")
    print(df.isnull().sum().sum())

    print("\nDuplicate records:", df.duplicated().sum())

    print("\nAttrition distribution:")
    print(df["Attrition"].value_counts())

    return df


def clean_hr_dataset(df):
    """Clean the dataset and encode the target."""

    df = df.copy()

    # Remove duplicate records
    df = df.drop_duplicates()

    # Remove constant and identifier columns
    columns_to_remove = [
        "EmployeeCount",
        "EmployeeNumber",
        "Over18",
        "StandardHours"
    ]

    df.drop(
        columns=columns_to_remove,
        errors="ignore",
        inplace=True
    )

    # Convert target labels
    df["Attrition"] = df["Attrition"].map({
        "Yes": 1,
        "No": 0
    })

    if df["Attrition"].isna().any():
        raise ValueError("Unexpected Attrition values.")

    if df.isnull().any().any():
        raise ValueError("Missing values detected after cleaning.")

    return df
