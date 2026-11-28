"""Step 2 - Data preparation.
Loads the dataset from the repo data folder, cleans it, drops unnecessary
columns, splits it into train/test sets and saves them locally. The workflow
passes these CSV files to the training job as an artifact."""
import pandas as pd
from sklearn.model_selection import train_test_split

DATA_PATH = "tourism_project/data/tourism.csv"
TARGET = "ProdTaken"

df = pd.read_csv(DATA_PATH)
print("Loaded:", df.shape)

# --- Duplicates: check BEFORE dropping CustomerID -----------------------------
# Rows that only look identical once the ID is removed are different customers,
# so we only drop rows that are duplicated including their CustomerID.
print("Fully duplicated rows:", df.duplicated().sum())
df = df.drop_duplicates()

# --- Drop unnecessary columns -------------------------------------------------
# 'Unnamed: 0' is a stray index column, CustomerID is only an identifier and
# Designation is a one-to-one copy of ProductPitched (redundant).
df = df.drop(columns=["Unnamed: 0", "CustomerID", "Designation"], errors="ignore")

# --- Clean inconsistent labels ------------------------------------------------
df["Gender"] = df["Gender"].replace({"Fe Male": "Female"})
df["MaritalStatus"] = df["MaritalStatus"].replace({"Unmarried": "Single"})  # data dictionary has only Single/Married/Divorced

# --- Fill any missing values (none in this dataset, kept for pipeline safety) -
num_cols = df.select_dtypes(include="number").columns.drop(TARGET)
cat_cols = df.select_dtypes(exclude="number").columns
df[num_cols] = df[num_cols].fillna(df[num_cols].median())
for c in cat_cols:
    df[c] = df[c].fillna(df[c].mode()[0])

print("After cleaning:", df.shape)

# --- Split (stratified because only ~19% of customers buy) -------------------
X = df.drop(columns=[TARGET])
y = df[TARGET]
Xtrain, Xtest, ytrain, ytest = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

Xtrain.to_csv("Xtrain.csv", index=False)
Xtest.to_csv("Xtest.csv", index=False)
ytrain.to_csv("ytrain.csv", index=False)
ytest.to_csv("ytest.csv", index=False)

print(f"Train: {Xtrain.shape} | Test: {Xtest.shape}")
print("Train positive rate:", round(ytrain.mean(), 3), "| Test positive rate:", round(ytest.mean(), 3))
print("Saved Xtrain.csv, Xtest.csv, ytrain.csv, ytest.csv")
