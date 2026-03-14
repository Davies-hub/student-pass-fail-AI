import pandas as pd
import os

path = os.path.join("data", "raw", "Student-Pass-Fail-Data.csv")

print("Dataset path:", path)

if not os.path.exists(path):
    print("❌ Dataset NOT found.")
else:
    print("✅ Dataset found!")

    df = pd.read_csv(path)

    print("\nShape of dataset:")
    print(df.shape)

    print("\nColumns:")
    print(df.columns)

    print("\nFirst 5 rows:")
    print(df.head())