import sys
import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

def main(input_path):
    if not os.path.exists(input_path):
        print(f"Input file not found: {input_path}")
        return

    # 1. Load
    df = pd.read_csv(input_path)
    print("Loaded:", df.shape)

    # 2. Quick overview
    print("\nColumns and null counts:")
    print(df.isnull().sum())

    # 3. Drop irrelevant columns (safe: ignore errors if not present)
    drop_cols = ['PassengerId', 'Name', 'Ticket', 'Cabin']
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])

    # 4. Handle missing values
    if 'Age' in df.columns:
        df['Age'] = df['Age'].fillna(df['Age'].median())
    if 'Fare' in df.columns:
        df['Fare'] = df['Fare'].fillna(df['Fare'].median())
    if 'Embarked' in df.columns:
        df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])

    # 5. Feature engineering: FamilySize
    if all(col in df.columns for col in ['SibSp', 'Parch']):
        df['FamilySize'] = df['SibSp'] + df['Parch'] + 1

    # 6. Encode categorical features
    if 'Sex' in df.columns:
        df['Sex'] = df['Sex'].map({'male': 0, 'female': 1}).astype(float)
    # One-hot encode Embarked if present
    if 'Embarked' in df.columns:
        df = pd.get_dummies(df, columns=['Embarked'], drop_first=True)

    # 7. Optional: extract Title if Name exists (keeps robustness)
    # (Only run if Name column was kept; earlier we dropped Name by default)

    # 8. Detect & cap outliers for Fare (99th percentile)
    if 'Fare' in df.columns:
        upper = df['Fare'].quantile(0.99)
        df['Fare'] = np.where(df['Fare'] > upper, upper, df['Fare'])

    # 9. Feature scaling for numeric columns commonly used
    numeric_candidates = ['Age', 'Fare', 'FamilySize', 'SibSp', 'Parch']
    num_cols = [c for c in numeric_candidates if c in df.columns]
    if num_cols:
        scaler = StandardScaler()
        df[num_cols] = scaler.fit_transform(df[num_cols])

    # 10. Final checks
    print("\nAfter cleaning - shape:", df.shape)
    print("Null counts now:")
    print(df.isnull().sum())

    # 11. Save cleaned dataset
    out_path = "titanic_cleaned.csv"
    df.to_csv(out_path, index=False)
    print(f"\nCleaned dataset saved to: {out_path}")

    # 12. Print few rows for quick verification
    print("\nPreview:")
    with pd.option_context('display.max_rows', 5, 'display.max_columns', None):
        print(df.head())

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python titanic_cleaning.py path/to/titanic.csv")
    else:
        main(sys.argv[1])
