
from src.preprocessing import (
    load_hr_dataset,
    clean_hr_dataset
)

file_path = (
    "data/raw/"
    "WA_Fn-UseC_-HR-Employee-Attrition.csv"
)

df = load_hr_dataset(file_path)

cleaned_df = clean_hr_dataset(df)

print("\nCleaned dataset shape:")
print(cleaned_df.shape)

print("\nTarget distribution:")
print(cleaned_df["Attrition"].value_counts())

print("\nFirst five records:")
print(cleaned_df.head())
