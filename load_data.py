import pandas as pd

REQUIRED_COLUMNS = [
    "date","product","sales","profit","revenue",
    "category","sub category","city","quantity","discount"
]

MANDATORY_COLUMNS = ["date", "sales"]

def get_file_path():
    return input("Enter CSV file path: ")

def load_data(path):
    try:
        df = pd.read_csv(path)
        print("Data Loaded Successfully")
        print(f"Shape: {df.shape}")
        return df
    except Exception as e:
        print("Loading Error:", e)
        return None

def validate_data(df):
    print("\nValidating Data...")

    df.columns = df.columns.str.strip().str.lower()

    missing_required = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    missing_mandatory = [c for c in MANDATORY_COLUMNS if c not in df.columns]

    print("Required missing:", missing_required)

    if missing_mandatory:
        print("CRITICAL MISSING:", missing_mandatory)
        return None

    print("Missing check passed")
    print("Columns:", len(df.columns))

    print("Duplicates:", df.duplicated().sum())

    return df