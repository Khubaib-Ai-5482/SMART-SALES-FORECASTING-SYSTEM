import pandas as pd

def feature_engineering(df):
    print("\n⚙ Feature Engineering Started...")

    df = df.copy()

    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["day"] = df["date"].dt.day
    df["weekday"] = df["date"].dt.weekday
    df["weekofyear"] = df["date"].dt.isocalendar().week.astype(int)

    df["profit_margin"] = df["profit"] / (df["sales"] + 1)
    df["discount_effect"] = df["sales"] * df["discount"]

    for i in range(1, 8):
        df[f"sales_lag_{i}"] = df["sales"].shift(i)

    df["rolling_mean_7"] = df["sales"].rolling(7).mean()
    df["rolling_mean_14"] = df["sales"].rolling(14).mean()
    df["rolling_mean_30"] = df["sales"].rolling(30).mean()

    df["rolling_std_7"] = df["sales"].rolling(7).std()

    df["cumulative_sales"] = df["sales"].cumsum()

    df = df.dropna()

    print("Feature Engineering Done")
    return df