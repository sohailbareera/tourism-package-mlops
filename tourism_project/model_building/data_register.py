"""Step 1 - Data registration.
Reads tourism.csv from the repo's data folder, validates the expected columns
and prints a short summary. Exits with an error if validation fails, which
stops the GitHub Actions pipeline before any later job runs."""
import sys
import pandas as pd

DATA_PATH = "tourism_project/data/tourism.csv"

EXPECTED_COLUMNS = [
    "CustomerID", "ProdTaken", "Age", "TypeofContact", "CityTier",
    "DurationOfPitch", "Occupation", "Gender", "NumberOfPersonVisiting",
    "NumberOfFollowups", "ProductPitched", "PreferredPropertyStar",
    "MaritalStatus", "NumberOfTrips", "Passport", "PitchSatisfactionScore",
    "OwnCar", "NumberOfChildrenVisiting", "Designation", "MonthlyIncome",
]

df = pd.read_csv(DATA_PATH)

missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
if missing:
    print(f"VALIDATION FAILED - missing columns: {missing}")
    sys.exit(1)

print("VALIDATION PASSED - all expected columns are present")
print(f"Rows: {df.shape[0]} | Columns: {df.shape[1]}")
print(f"Target balance (ProdTaken):\n{df['ProdTaken'].value_counts(normalize=True).round(3)}")
print(f"Columns with missing values: {df.isna().sum()[df.isna().sum() > 0].to_dict()}")
print(f"Dataset registered from: {DATA_PATH}")
