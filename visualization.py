import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

sns.set_style("whitegrid")

def visualize(df):

    total_sales   = df["sales"].sum()
    total_profit  = df["profit"].sum() if "profit" in df.columns else 0
    total_revenue = df["revenue"].sum() if "revenue" in df.columns else total_sales
    total_orders  = len(df)
    avg_order     = total_sales / total_orders if total_orders else 0
    margin_pct    = (total_profit / total_revenue * 100) if total_revenue else 0
    total_qty     = df["quantity"].sum() if "quantity" in df.columns else 0
    avg_discount  = df["discount"].mean() * 100 if "discount" in df.columns else 0

    print(f"Total Sales : {total_sales:,.2f}")
    print(f"Total Profit : {total_profit:,.2f}")
    print(f"Total Revenue : {total_revenue:,.2f}")
    print(f"Total Orders : {total_orders}")
    print(f"Avg Order Value : {avg_order:,.2f}")
    print(f"Profit Margin % : {margin_pct:.2f}%")
    print(f"Total Quantity : {total_qty}")
    print(f"Avg Discount % : {avg_discount:.2f}%")

    plt.figure(figsize=(6,4))
    sns.histplot(df["sales"], kde=True, color="blue")
    plt.title("Sales Distribution")
    plt.show()

    if "profit" in df.columns:
        plt.figure(figsize=(6,4))
        sns.regplot(x="sales", y="profit", data=df, scatter_kws={"alpha":0.3})
        plt.title("Sales vs Profit Relationship")
        plt.show()

    if "discount" in df.columns:
        plt.figure(figsize=(6,4))
        sns.lineplot(x="discount", y="sales", data=df)
        plt.title("Discount vs Sales")
        plt.show()

    if "category" in df.columns:
        plt.figure(figsize=(7,4))
        sns.barplot(x="category", y="sales", data=df, estimator=sum)
        plt.title("Category vs Sales")
        plt.xticks(rotation=30)
        plt.show()


    if "city" in df.columns:
        top_cities = df.groupby("city")["sales"].sum().sort_values(ascending=False).head(10)

        plt.figure(figsize=(7,4))
        sns.barplot(x=top_cities.index, y=top_cities.values)
        plt.title("Top Cities by Sales")
        plt.xticks(rotation=40)
        plt.show()


    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
        time_data = df.groupby("date")["sales"].sum().reset_index()

        plt.figure(figsize=(8,4))
        sns.lineplot(x="date", y="sales", data=time_data)
        plt.title("Sales Trend Over Time")
        plt.xticks(rotation=30)
        plt.show()

    if "date" in df.columns:
        df["weekday"] = df["date"].dt.day_name()

        plt.figure(figsize=(6,4))
        sns.barplot(x="weekday", y="sales", data=df, estimator="mean")
        plt.title("Weekday vs Sales")
        plt.xticks(rotation=30)
        plt.show()


    if "product" in df.columns:
        top_products = df.groupby("product")["sales"].sum().nlargest(10)

        plt.figure(figsize=(7,4))
        sns.barplot(x=top_products.values, y=top_products.index)
        plt.title("Top 10 Products")
        plt.show()

    plt.figure(figsize=(7,5))
    sns.heatmap(df.corr(numeric_only=True), cmap="coolwarm")
    plt.title("Correlation Matrix")
    plt.show()