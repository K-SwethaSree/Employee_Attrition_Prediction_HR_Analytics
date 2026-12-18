
from src.preprocessing import (
    load_hr_dataset,
    clean_hr_dataset
)

from src.feature_engineering import (
    create_hr_features,
    separate_features_target
)


file_path = (
    "data/raw/"
    "WA_Fn-UseC_-HR-Employee-Attrition.csv"
)

# Step 1: Load dataset
df = load_hr_dataset(file_path)

# Step 2: Clean dataset
df = clean_hr_dataset(df)

# Step 3: Create additional features
df = create_hr_features(df)

# Step 4: Separate input and output
X, y = separate_features_target(df)

print("\nNew dataset shape:", df.shape)

print("\nNew feature columns:")

print(
    df[
        [
            "PromotionStagnationRatio",
            "SatisfactionTenureInteraction"
        ]
    ].head()
)

print("\nInput feature shape:", X.shape)

print("\nTarget shape:", y.shape)

print("\nTarget distribution:")
print(y.value_counts())

print("\nFeature data types:")
print(X.dtypes)

print("\nFeature engineering completed!")
