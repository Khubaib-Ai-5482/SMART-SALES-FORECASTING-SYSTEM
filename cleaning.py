import pandas as pd

def clean_data(df):
    print("Cleaning Data...")

    df = df.copy()

    df.columns = df.columns.str.lower()

    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    df = df.dropna(subset=["date"])

    num_cols = df.select_dtypes(include="number").columns
    df[num_cols] = df[num_cols].fillna(df[num_cols].median())

    cat_cols = df.select_dtypes(include="object").columns
    df[cat_cols] = df[cat_cols].fillna("unknown")

    df = df.drop_duplicates()

    df = df[df["sales"] >= 0]
    df = df[df["profit"] >= -100000]

    print("Cleaning Done")
    return df
