import os
import shutil
import uuid
import pandas as pd

COLUMNS = [
    "response_id",
    "is_anonymous",
    "employee_id",
    "name",
    "department",
    "satisfaction_score",
    "tenure_years",
    "last_promotion_years",
    "work_life_balance",
    "salary_level",
    "feedback_text",
    "timestamp"
]

LEGACY_COLUMNS = [
    "employee_id",
    "name",
    "department",
    "satisfaction_score",
    "tenure_years",
    "last_promotion_years",
    "work_life_balance",
    "salary_level",
    "feedback_text",
    "timestamp"
]


def get_project_dir():
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def get_data_dir():
    path = os.path.join(get_project_dir(), "data")
    os.makedirs(path, exist_ok=True)
    return path


def get_feedback_filepath():
    return os.path.join(get_data_dir(), "feedback.csv")


def get_template_filepath():
    return os.path.join(get_data_dir(), "feedback_template.csv")


def _upgrade_schema(df):
    df = df.copy()

    if "response_id" not in df.columns:
        df.insert(
            0,
            "response_id",
            ["LEGACY_" + str(i + 1) for i in range(len(df))]
        )

    if "is_anonymous" not in df.columns:
        df["is_anonymous"] = False

    for col in COLUMNS:
        if col not in df.columns:
            df[col] = None

    df["is_anonymous"] = (
        df["is_anonymous"]
        .fillna(False)
        .astype(str)
        .str.lower()
        .isin(["true", "1", "yes"])
    )

    return df[COLUMNS]


def load_feedback_data():
    path = get_feedback_filepath()
    template = get_template_filepath()

    if not os.path.exists(path):
        if os.path.exists(template):
            shutil.copy2(template, path)
        else:
            empty = pd.DataFrame(columns=COLUMNS)
            empty.to_csv(path, index=False)
            return empty

    try:
        df = pd.read_csv(path)
        upgraded = _upgrade_schema(df)

        # Migrate old CSV format while preserving existing records.
        if list(df.columns) != COLUMNS:
            save_feedback_data(upgraded)

        return upgraded
    except Exception as exc:
        raise RuntimeError(
            f"Unable to read feedback database: {exc}"
        ) from exc


def save_feedback_data(df):
    try:
        clean = _upgrade_schema(df)
        path = get_feedback_filepath()
        temp_path = path + ".tmp"
        clean.to_csv(temp_path, index=False)
        os.replace(temp_path, path)
        return True
    except Exception:
        return False


def add_survey_response(
    is_anonymous,
    employee_id,
    name,
    department,
    satisfaction_score,
    tenure_years,
    last_promotion_years,
    work_life_balance,
    salary_level,
    feedback_text,
    timestamp
):
    anonymous = bool(is_anonymous)

    record = {
        "response_id": str(uuid.uuid4()),
        "is_anonymous": anonymous,
        "employee_id": "" if anonymous else str(employee_id).strip(),
        "name": "" if anonymous else str(name).strip(),
        "department": str(department).strip(),
        "satisfaction_score": int(satisfaction_score),
        "tenure_years": float(tenure_years),
        "last_promotion_years": float(last_promotion_years),
        "work_life_balance": int(work_life_balance),
        "salary_level": str(salary_level),
        "feedback_text": str(feedback_text).strip(),
        "timestamp": str(timestamp)
    }

    df = load_feedback_data()
    updated = pd.concat(
        [df, pd.DataFrame([record])],
        ignore_index=True
    )

    return save_feedback_data(updated)