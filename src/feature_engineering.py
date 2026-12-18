
import pandas as pd


def create_hr_features(df):

    df = df.copy()

    required_columns = [
        "YearsSinceLastPromotion",
        "YearsAtCompany",
        "JobSatisfaction"
    ]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(
                f"Required feature missing: {column}"
            )

    # Feature 1: Promotion stagnation ratio
    df["PromotionStagnationRatio"] = (
        df["YearsSinceLastPromotion"]
        /
        df["YearsAtCompany"].replace(0, 1)
    )

    # Set ratio to zero for zero-tenure employees
    df.loc[
        df["YearsAtCompany"] == 0,
        "PromotionStagnationRatio"
    ] = 0

    # Feature 2: Satisfaction-tenure interaction
    df["SatisfactionTenureInteraction"] = (
        df["JobSatisfaction"]
        * df["YearsAtCompany"]
    )

    return df


def separate_features_target(df):

    X = df.drop(columns=["Attrition"])
    y = df["Attrition"]

    return X, y
