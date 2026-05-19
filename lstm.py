import numpy as np
import torch
import torch.nn as nn
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")

class LSTMModel(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size,
            128,
            num_layers=2,
            batch_first=True,
            dropout=0.2
        )
        self.fc = nn.Sequential(
            nn.Linear(128, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])

def train_model(df, target_col="sales", window=14):

    numeric_cols = [
        c for c in df.select_dtypes(include=[np.number]).columns
        if not c.endswith("_original")
    ]

    data = df[numeric_cols].values

    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(data)

    target_idx = numeric_cols.index(target_col)

    X, y = [], []

    for i in range(len(scaled) - window):
        X.append(scaled[i:i+window])
        y.append(scaled[i+window][target_idx])

    X = torch.tensor(np.array(X), dtype=torch.float32)
    y = torch.tensor(np.array(y), dtype=torch.float32)

    model = LSTMModel(X.shape[2])

    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    loss_fn = nn.MSELoss()

    epochs = 30

    for _ in range(epochs):
        model.train()
        pred = model(X).squeeze()
        loss = loss_fn(pred, y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    return model, scaler, numeric_cols

def forecast(model, scaler, df, numeric_cols, target_col="sales", window=14):

    data = df[numeric_cols].values
    scaled = scaler.transform(data)

    target_idx = numeric_cols.index(target_col)

    last = scaled[-window:]
    seq = torch.tensor(last, dtype=torch.float32).unsqueeze(0)

    preds = []

    model.eval()

    for _ in range(30):
        with torch.no_grad():
            p = model(seq).item()

        dummy = np.zeros((1, len(numeric_cols)))
        dummy[0, target_idx] = p

        inv = scaler.inverse_transform(dummy)
        real = max(0, inv[0, target_idx])

        preds.append(real)

        new_row = last[-1:].copy()
        new_row[0, target_idx] = p

        last = np.vstack([last[1:], new_row])
        seq = torch.tensor(last, dtype=torch.float32).unsqueeze(0)

    return preds

def calculate_kpis(df):

    total_sales   = df["sales"].sum()
    total_profit  = df["profit"].sum() if "profit" in df.columns else 0
    total_orders  = len(df)
    avg_order     = total_sales / total_orders if total_orders else 0
    total_qty     = df["quantity"].sum() if "quantity" in df.columns else 0
    avg_discount  = df["discount"].mean() * 100 if "discount" in df.columns else 0

    kpis = {
        "total_sales": total_sales,
        "total_profit": total_profit,
        "total_orders": total_orders,
        "avg_order": avg_order,
        "total_qty": total_qty,
        "avg_discount": avg_discount
    }

    return kpis

def plot_sales_distribution(df):
    plt.figure(figsize=(6,4))
    sns.histplot(df["sales"], kde=True)
    plt.title("Sales Distribution")
    plt.show()


def plot_sales_vs_profit(df):
    if "profit" in df.columns:
        plt.figure(figsize=(6,4))
        sns.regplot(x="sales", y="profit", data=df)
        plt.title("Sales vs Profit Relationship")
        plt.show()


def plot_discount_vs_sales(df):
    if "discount" in df.columns:
        plt.figure(figsize=(6,4))
        sns.lineplot(x="discount", y="sales", data=df)
        plt.title("Discount vs Sales Impact")
        plt.show()


def plot_category_sales(df):
    if "category" in df.columns:
        plt.figure(figsize=(7,4))
        sns.barplot(x="category", y="sales", data=df, estimator=sum)
        plt.xticks(rotation=30)
        plt.title("Category-wise Sales")
        plt.show()


def plot_city_sales(df):
    if "city" in df.columns:
        top_cities = df.groupby("city")["sales"].sum().nlargest(10)

        plt.figure(figsize=(7,4))
        sns.barplot(x=top_cities.values, y=top_cities.index)
        plt.title("Top Cities by Sales")
        plt.show()


def plot_time_series(df):
    df["date"] = pd.to_datetime(df["date"])
    time_data = df.groupby("date")["sales"].sum().reset_index()

    plt.figure(figsize=(8,4))
    sns.lineplot(x="date", y="sales", data=time_data)
    plt.title("Sales Trend Over Time")
    plt.xticks(rotation=30)
    plt.show()


def plot_weekday_pattern(df):
    df["date"] = pd.to_datetime(df["date"])
    df["weekday"] = df["date"].dt.day_name()

    plt.figure(figsize=(6,4))
    sns.barplot(x="weekday", y="sales", data=df, estimator=np.mean)
    plt.xticks(rotation=30)
    plt.title("Weekday Sales Pattern")
    plt.show()


def plot_correlation(df):
    plt.figure(figsize=(7,5))
    sns.heatmap(df.corr(numeric_only=True), cmap="coolwarm")
    plt.title("Correlation Matrix (ML Feature Insight)")
    plt.show()