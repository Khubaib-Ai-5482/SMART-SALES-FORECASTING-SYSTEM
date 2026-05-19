import pandas as pd
import numpy as np
import seaborn as sns
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import torch
import torch.nn as nn
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from datetime import datetime

st.set_page_config(
    page_title="Sales Intelligence Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Sora:wght@300;400;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Sora', sans-serif;
    background-color: #080c14;
    color: #e2e8f0;
}

.main { background-color: #080c14; }

.block-container {
    padding: 2rem 3rem 4rem;
    max-width: 1400px;
}

/* Hero Header */
.hero-header {
    background: linear-gradient(135deg, #0f1f3d 0%, #0d2137 50%, #0a0f1e 100%);
    border: 1px solid rgba(56, 189, 248, 0.15);
    border-radius: 20px;
    padding: 2.5rem 3rem;
    margin-bottom: 2.5rem;
    position: relative;
    overflow: hidden;
}
.hero-header::before {
    content: '';
    position: absolute;
    top: -60px; right: -60px;
    width: 220px; height: 220px;
    background: radial-gradient(circle, rgba(56,189,248,0.08) 0%, transparent 70%);
    border-radius: 50%;
}
.hero-header h1 {
    font-family: 'Space Mono', monospace;
    font-size: 2rem;
    font-weight: 700;
    background: linear-gradient(90deg, #38bdf8, #818cf8);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0.3rem;
}
.hero-header p {
    color: #94a3b8;
    font-size: 0.95rem;
    font-weight: 300;
}

/* Section Labels */
.section-label {
    font-family: 'Space Mono', monospace;
    font-size: 0.65rem;
    letter-spacing: 0.2em;
    color: #38bdf8;
    text-transform: uppercase;
    margin-bottom: 0.5rem;
}
.section-title {
    font-size: 1.35rem;
    font-weight: 600;
    color: #f1f5f9;
    margin-bottom: 1.5rem;
}

/* KPI Cards */
.kpi-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 1rem;
    margin-bottom: 2rem;
}
.kpi-card {
    background: linear-gradient(145deg, #0f1a2e, #111827);
    border: 1px solid rgba(56,189,248,0.12);
    border-radius: 14px;
    padding: 1.2rem 1.5rem;
    position: relative;
    overflow: hidden;
    transition: border-color 0.2s;
}
.kpi-card:hover { border-color: rgba(56,189,248,0.35); }
.kpi-card::after {
    content: '';
    position: absolute;
    bottom: 0; left: 0;
    width: 100%; height: 3px;
    background: linear-gradient(90deg, #38bdf8, #818cf8);
    opacity: 0.6;
}
.kpi-label {
    font-size: 0.72rem;
    color: #64748b;
    font-family: 'Space Mono', monospace;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    margin-bottom: 0.4rem;
}
.kpi-value {
    font-size: 1.8rem;
    font-weight: 700;
    color: #f8fafc;
    line-height: 1;
}
.kpi-sub {
    font-size: 0.72rem;
    color: #38bdf8;
    margin-top: 0.3rem;
}
.kpi-icon {
    position: absolute;
    top: 1rem; right: 1.2rem;
    font-size: 1.6rem;
    opacity: 0.2;
}

/* Chart Panels */
.chart-panel {
    background: #0c1525;
    border: 1px solid rgba(255,255,255,0.06);
    border-radius: 16px;
    padding: 1.4rem 1.5rem 1rem;
    margin-bottom: 1.2rem;
}
.chart-panel-title {
    font-size: 0.8rem;
    font-family: 'Space Mono', monospace;
    color: #94a3b8;
    margin-bottom: 0.8rem;
    letter-spacing: 0.06em;
}

/* Upload Area */
.upload-area {
    background: linear-gradient(145deg, #0c1525, #0f1a2e);
    border: 2px dashed rgba(56,189,248,0.25);
    border-radius: 16px;
    padding: 2.5rem;
    text-align: center;
    margin: 1.5rem 0;
}
.upload-area h3 {
    color: #38bdf8;
    font-family: 'Space Mono', monospace;
    font-size: 1.1rem;
    margin-bottom: 0.4rem;
}
.upload-area p { color: #64748b; font-size: 0.88rem; }

/* Column Pill Tags */
.pill-grid {
    display: flex; flex-wrap: wrap; gap: 0.4rem;
    margin: 0.6rem 0 1.4rem;
}
.pill {
    background: rgba(56,189,248,0.08);
    border: 1px solid rgba(56,189,248,0.2);
    border-radius: 100px;
    padding: 0.2rem 0.75rem;
    font-size: 0.72rem;
    font-family: 'Space Mono', monospace;
    color: #7dd3fc;
}
.pill.required {
    background: rgba(251,113,133,0.1);
    border-color: rgba(251,113,133,0.3);
    color: #fda4af;
}

/* Forecast Metrics */
.forecast-metric {
    background: linear-gradient(145deg, #0a1628, #0d1f35);
    border: 1px solid rgba(129,140,248,0.2);
    border-radius: 12px;
    padding: 1rem 1.4rem;
    text-align: center;
}
.forecast-metric .val {
    font-size: 1.6rem;
    font-weight: 700;
    color: #818cf8;
}
.forecast-metric .lbl {
    font-size: 0.7rem;
    color: #64748b;
    font-family: 'Space Mono', monospace;
    letter-spacing: 0.08em;
}

/* Column Rename UI */
.col-orig-pill {
    background: rgba(56,189,248,0.07);
    border: 1px solid rgba(56,189,248,0.18);
    border-radius: 8px;
    padding: 6px 12px;
    font-family: 'Space Mono', monospace;
    font-size: 0.78rem;
    color: #7dd3fc;
}

/* Streamlit overrides */
div[data-testid="stFileUploader"] > label { display: none; }
.stButton > button {
    background: linear-gradient(135deg, #1d4ed8, #4338ca) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 0.65rem 2rem !important;
    font-family: 'Space Mono', monospace !important;
    font-size: 0.85rem !important;
    letter-spacing: 0.05em !important;
    width: 100%;
    transition: opacity 0.2s !important;
}
.stButton > button:hover { opacity: 0.85 !important; }
.stProgress > div > div { background: linear-gradient(90deg, #38bdf8, #818cf8) !important; }
div[data-testid="stMetric"] { display: none; }
.element-container:has(hr) hr {
    border-color: rgba(255,255,255,0.06) !important;
}
</style>
""", unsafe_allow_html=True)


# ── Helpers ────────────────────────────────────────────────────────────────────

def apply_chart_style(ax, fig):
    fig.patch.set_facecolor("#0c1525")
    ax.set_facecolor("#0c1525")
    ax.tick_params(colors="#64748b", labelsize=8)
    ax.xaxis.label.set_color("#64748b")
    ax.yaxis.label.set_color("#64748b")
    for spine in ax.spines.values():
        spine.set_edgecolor((1, 1, 1, 0.05))
    ax.grid(color="#1e293b", linewidth=0.5, linestyle="--")
    ax.set_axisbelow(True)


ACCENT  = "#38bdf8"
ACCENT2 = "#818cf8"
ACCENT3 = "#34d399"
PALETTE = [ACCENT, ACCENT2, ACCENT3, "#fb923c", "#f472b6", "#facc15"]


def fmt_number(n):
    if abs(n) >= 1_000_000:
        return f"{n/1_000_000:.1f}M"
    if abs(n) >= 1_000:
        return f"{n/1_000:.1f}K"
    return f"{n:,.0f}"


def kpi_card(icon, label, value, sub=""):
    return f"""
    <div class="kpi-card">
        <div class="kpi-icon">{icon}</div>
        <div class="kpi-label">{label}</div>
        <div class="kpi-value">{value}</div>
        {"<div class='kpi-sub'>" + sub + "</div>" if sub else ""}
    </div>"""


# ── Data Loading ───────────────────────────────────────────────────────────────

def load_data(file):
    df = pd.read_csv(file)
    # Normalize column names: strip whitespace, lowercase, replace spaces with underscores
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
    return df


# ── Column Renamer ─────────────────────────────────────────────────────────────

def column_renamer(df):
    """
    Displays an interactive column rename UI after CSV upload.
    Users can map their column names to the expected dashboard names.
    Returns a new DataFrame with the renamed columns applied.
    """

    # Expected column names and their requirement status
    EXPECTED = {
        "date":         "required",
        "sales":        "required",
        "profit":       "optional",
        "revenue":      "optional",
        "category":     "optional",
        "sub_category": "optional",
        "product":      "optional",
        "city":         "optional",
        "quantity":     "optional",
        "discount":     "optional",
    }

    st.markdown("---")
    st.markdown('<div class="section-label">Column Setup</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Rename Your Columns</div>', unsafe_allow_html=True)
    st.markdown(
        '<p style="color:#64748b;font-size:0.85rem;margin:-0.8rem 0 1.2rem;">'
        'If your CSV column names do not match the expected names, rename them here. '
        '<b style="color:#fda4af;">date</b> and <b style="color:#fda4af;">sales</b> '
        'are required. All others are optional.</p>',
        unsafe_allow_html=True
    )

    rename_map = {}

    with st.expander("🔧 Open Column Renamer", expanded=True):

        # Column header row
        h1, h2, h3 = st.columns([2, 0.35, 2])
        with h1:
            st.markdown(
                '<p style="font-size:0.68rem;color:#475569;font-family:Space Mono,monospace;'
                'letter-spacing:0.12em;margin-bottom:4px;">YOUR COLUMN NAME</p>',
                unsafe_allow_html=True
            )
        with h3:
            st.markdown(
                '<p style="font-size:0.68rem;color:#475569;font-family:Space Mono,monospace;'
                'letter-spacing:0.12em;margin-bottom:4px;">RENAME TO (leave blank to keep as-is)</p>',
                unsafe_allow_html=True
            )

        st.markdown(
            '<hr style="border-color:rgba(255,255,255,0.05);margin:0 0 0.6rem;">',
            unsafe_allow_html=True
        )

        # One row per detected column
        for orig_col in df.columns:
            c1, c2, c3 = st.columns([2, 0.35, 2])

            with c1:
                # Mark columns that already match an expected name
                if orig_col in EXPECTED:
                    req_badge = (
                        ' <span style="background:rgba(251,113,133,0.15);color:#fda4af;'
                        'font-size:0.6rem;border-radius:4px;padding:1px 6px;margin-left:4px;">'
                        'required</span>'
                        if EXPECTED[orig_col] == "required" else
                        ' <span style="background:rgba(250,204,21,0.1);color:#fbbf24;'
                        'font-size:0.6rem;border-radius:4px;padding:1px 6px;margin-left:4px;">'
                        'optional</span>'
                    )
                    tick = "✅ "
                else:
                    req_badge = ""
                    tick = ""

                st.markdown(
                    f'<div class="col-orig-pill" style="margin-top:6px;">'
                    f'{tick}{orig_col}{req_badge}</div>',
                    unsafe_allow_html=True
                )

            with c2:
                st.markdown(
                    '<div style="text-align:center;padding-top:10px;'
                    'color:#334155;font-size:1.1rem;">→</div>',
                    unsafe_allow_html=True
                )

            with c3:
                new_name = st.text_input(
                    label=f"rename_{orig_col}",
                    placeholder=f"{orig_col}  (type new name or leave blank)",
                    key=f"col_rename_{orig_col}",
                    label_visibility="collapsed",
                )
                stripped = new_name.strip()
                if stripped and stripped != orig_col:
                    rename_map[orig_col] = stripped

        st.markdown(
            '<hr style="border-color:rgba(255,255,255,0.05);margin:0.6rem 0;">',
            unsafe_allow_html=True
        )

        # Live validation — check required columns after applying renames
        final_cols  = {rename_map.get(c, c) for c in df.columns}
        missing_req = [r for r in ["date", "sales"] if r not in final_cols]

        if missing_req:
            st.warning(
                f"⚠️ Required columns still missing: **{', '.join(missing_req)}**  \n"
                "Please rename them above, or make sure your CSV contains these columns."
            )
        else:
            st.success("✅ All required columns are present — ready for analysis!")

    # Apply the rename map to the dataframe
    if rename_map:
        df = df.rename(columns=rename_map)
        rename_summary = "  ·  ".join([f"`{k}` → `{v}`" for k, v in rename_map.items()])
        st.info(f"🔄 Columns renamed: {rename_summary}")

    return df


# ── Validation & Cleaning ──────────────────────────────────────────────────────

def check_columns(df):
    """Checks that the two mandatory columns exist. Returns None if missing."""
    missing = [c for c in ["date", "sales"] if c not in df.columns]
    if missing:
        st.error(f"❌ Missing mandatory columns: {', '.join(missing)}")
        return None
    return df


def clean_data(df):
    """
    Cleans the dataframe:
    - Parses the date column and drops invalid rows
    - Fills numeric nulls with column medians
    - Label-encodes categorical columns, preserving originals for chart display
    Returns (cleaned_df, label_encoders_dict)
    """
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"])

    num_cols = df.select_dtypes(include="number").columns
    df[num_cols] = df[num_cols].fillna(df[num_cols].median())

    encoders = {}
    cat_cols = df.select_dtypes(include="object").columns
    for col in cat_cols:
        df[col] = df[col].fillna("Unknown")
        df[f"{col}_original"] = df[col].astype(str)   # keep original labels for display
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        encoders[col] = le

    return df, encoders


def decode_column(df, col, encoders):
    """Return the original string labels for a label-encoded column."""
    if col in encoders and f"{col}_original" in df.columns:
        return df[f"{col}_original"]
    return df[col].astype(str)


def feature_engineering(df):
    """Adds time-based and lag features required for LSTM training."""
    df["year"]    = df["date"].dt.year
    df["month"]   = df["date"].dt.month
    df["weekday"] = df["date"].dt.weekday
    df["lag_1"]   = df["sales"].shift(1)
    df["lag_7"]   = df["sales"].shift(7)
    return df.dropna()


# ── Visualization ──────────────────────────────────────────────────────────────

def visualize(df, encoders):

    total_sales   = df["sales"].sum()
    total_profit  = df["profit"].sum()   if "profit"   in df.columns else 0
    total_revenue = df["revenue"].sum()  if "revenue"  in df.columns else total_sales
    total_orders  = len(df)
    avg_order     = total_sales / total_orders if total_orders else 0
    margin_pct    = (total_profit / total_revenue * 100) if total_revenue else 0
    total_qty     = df["quantity"].sum() if "quantity" in df.columns else 0
    avg_discount  = df["discount"].mean() * 100 if "discount" in df.columns else 0

    st.markdown('<div class="section-label">Performance Overview</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Business KPIs at a Glance</div>', unsafe_allow_html=True)

    cards_html = f"""
    <div class="kpi-grid">
        {kpi_card("💰", "Total Sales",     fmt_number(total_sales),   f"Across {total_orders:,} orders")}
        {kpi_card("📈", "Total Profit",    fmt_number(total_profit),  f"{margin_pct:.1f}% margin")}
        {kpi_card("💵", "Revenue",         fmt_number(total_revenue), "Gross revenue")}
        {kpi_card("🛒", "Avg Order Value", f"{avg_order:,.2f}",       "Per transaction")}
        {kpi_card("📦", "Units Sold",      fmt_number(total_qty),     "Total quantity")}
        {kpi_card("🏷️", "Avg Discount",   f"{avg_discount:.1f}%",    "Discount rate")}
    </div>
    """
    st.markdown(cards_html, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown('<div class="section-label">Trend Analysis</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Sales & Revenue Insights</div>', unsafe_allow_html=True)

    c1, c2 = st.columns(2)

    with c1:
        st.markdown('<div class="chart-panel"><div class="chart-panel-title">📈 Sales Trend Over Time</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(4, 2.2))
        series = df.set_index("date")["sales"].resample("W").sum()
        ax.fill_between(series.index, series.values, alpha=0.15, color=ACCENT)
        ax.plot(series.index, series.values, color=ACCENT, linewidth=1.5)
        apply_chart_style(ax, fig)
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: fmt_number(x)))
        plt.tight_layout()
        st.pyplot(fig)
        st.markdown('</div>', unsafe_allow_html=True)

    with c2:
        st.markdown('<div class="chart-panel"><div class="chart-panel-title">📅 Monthly Sales Distribution</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(4, 2.2))
        month_names = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
        monthly = df.groupby("month")["sales"].sum().reindex(range(1, 13), fill_value=0)
        ax.bar(
            [month_names[m-1] for m in monthly.index],
            monthly.values,
            color=[ACCENT if v == monthly.max() else ACCENT2 for v in monthly.values],
            width=0.65, edgecolor="none"
        )
        apply_chart_style(ax, fig)
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: fmt_number(x)))
        plt.xticks(rotation=35, fontsize=7)
        plt.tight_layout()
        st.pyplot(fig)
        st.markdown('</div>', unsafe_allow_html=True)

    c3, c4 = st.columns(2)

    with c3:
        st.markdown('<div class="chart-panel"><div class="chart-panel-title">🗓️ Average Sales by Weekday</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(4, 2.2))
        days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        weekly = df.groupby("weekday")["sales"].mean().reindex(range(7), fill_value=0)
        ax.bar(
            [days[d] for d in weekly.index],
            weekly.values,
            color=PALETTE[:7],
            width=0.6, edgecolor="none"
        )
        apply_chart_style(ax, fig)
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: fmt_number(x)))
        plt.tight_layout()
        st.pyplot(fig)
        st.markdown('</div>', unsafe_allow_html=True)

    with c4:
        if "category" in df.columns:
            st.markdown('<div class="chart-panel"><div class="chart-panel-title">🥧 Sales Share by Category</div>', unsafe_allow_html=True)
            cat_labels = decode_column(df, "category", encoders)
            cat_sales  = df.copy()
            cat_sales["cat_label"] = cat_labels
            cat_data = cat_sales.groupby("cat_label")["sales"].sum()

            fig, ax = plt.subplots(figsize=(4, 2.2))
            wedges, texts, autotexts = ax.pie(
                cat_data.values,
                labels=None,
                autopct="%1.1f%%",
                colors=PALETTE[:len(cat_data)],
                startangle=140,
                pctdistance=0.78,
                wedgeprops=dict(edgecolor="#0c1525", linewidth=2)
            )
            for t in autotexts:
                t.set_color("#f1f5f9"); t.set_fontsize(7)
            ax.legend(
                cat_data.index.tolist(),
                loc="center left", bbox_to_anchor=(1, 0.5),
                fontsize=7, frameon=False,
                labelcolor="#94a3b8"
            )
            fig.patch.set_facecolor("#0c1525")
            plt.tight_layout()
            st.pyplot(fig)
            st.markdown('</div>', unsafe_allow_html=True)

    c5, c6 = st.columns(2)

    with c5:
        if "product" in df.columns:
            st.markdown('<div class="chart-panel"><div class="chart-panel-title">🏆 Top 10 Products by Sales</div>', unsafe_allow_html=True)
            prod_labels = decode_column(df, "product", encoders)
            prod_df = df.copy()
            prod_df["product_label"] = prod_labels
            top_prods = prod_df.groupby("product_label")["sales"].sum().nlargest(10).sort_values()

            fig, ax = plt.subplots(figsize=(4, 2.5))
            bars = ax.barh(top_prods.index, top_prods.values, color=ACCENT2, edgecolor="none", height=0.65)
            bars[-1].set_color(ACCENT)
            apply_chart_style(ax, fig)
            ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: fmt_number(x)))
            ax.tick_params(axis="y", labelsize=7)
            plt.tight_layout()
            st.pyplot(fig)
            st.markdown('</div>', unsafe_allow_html=True)

    with c6:
        if "city" in df.columns:
            st.markdown('<div class="chart-panel"><div class="chart-panel-title">🌍 Top 10 Cities by Sales</div>', unsafe_allow_html=True)
            city_labels = decode_column(df, "city", encoders)
            city_df = df.copy()
            city_df["city_label"] = city_labels
            top_cities = city_df.groupby("city_label")["sales"].sum().nlargest(10).sort_values()

            fig, ax = plt.subplots(figsize=(4, 2.5))
            bars = ax.barh(top_cities.index, top_cities.values, color=ACCENT3, edgecolor="none", height=0.65)
            bars[-1].set_color(ACCENT)
            apply_chart_style(ax, fig)
            ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: fmt_number(x)))
            ax.tick_params(axis="y", labelsize=7)
            plt.tight_layout()
            st.pyplot(fig)
            st.markdown('</div>', unsafe_allow_html=True)

    c7, c8 = st.columns(2)

    with c7:
        if "profit" in df.columns:
            st.markdown('<div class="chart-panel"><div class="chart-panel-title">📍 Profit vs Sales Scatter</div>', unsafe_allow_html=True)
            fig, ax = plt.subplots(figsize=(4, 2.2))
            ax.scatter(df["sales"], df["profit"], color=ACCENT, alpha=0.4, s=18, edgecolors="none")
            z = np.polyfit(df["sales"], df["profit"], 1)
            p = np.poly1d(z)
            x_line = np.linspace(df["sales"].min(), df["sales"].max(), 100)
            ax.plot(x_line, p(x_line), color="#fb923c", linewidth=1.2, linestyle="--")
            apply_chart_style(ax, fig)
            ax.set_xlabel("Sales"); ax.set_ylabel("Profit")
            plt.tight_layout()
            st.pyplot(fig)
            st.markdown('</div>', unsafe_allow_html=True)

    with c8:
        if "discount" in df.columns:
            st.markdown('<div class="chart-panel"><div class="chart-panel-title">💸 Discount Impact on Avg Sales</div>', unsafe_allow_html=True)
            fig, ax = plt.subplots(figsize=(4, 2.2))
            disc_data = df.groupby("discount")["sales"].mean()
            ax.fill_between(disc_data.index, disc_data.values, alpha=0.12, color="#fb923c")
            ax.plot(disc_data.index, disc_data.values, color="#fb923c", linewidth=1.5)
            apply_chart_style(ax, fig)
            ax.set_xlabel("Discount"); ax.set_ylabel("Avg Sales")
            ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: fmt_number(x)))
            plt.tight_layout()
            st.pyplot(fig)
            st.markdown('</div>', unsafe_allow_html=True)

    if "sub_category" in df.columns:
        st.markdown('<div class="chart-panel"><div class="chart-panel-title">📂 Sub-Category Sales Breakdown</div>', unsafe_allow_html=True)
        subcat_labels = decode_column(df, "sub_category", encoders)
        subcat_df = df.copy()
        subcat_df["subcat_label"] = subcat_labels
        subcat_data = subcat_df.groupby("subcat_label")["sales"].sum().sort_values(ascending=False)

        fig, ax = plt.subplots(figsize=(8, 2.2))
        colors_list = [PALETTE[i % len(PALETTE)] for i in range(len(subcat_data))]
        ax.bar(subcat_data.index, subcat_data.values, color=colors_list, edgecolor="none", width=0.7)
        apply_chart_style(ax, fig)
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: fmt_number(x)))
        plt.xticks(rotation=40, ha="right", fontsize=7.5)
        plt.tight_layout()
        st.pyplot(fig)
        st.markdown('</div>', unsafe_allow_html=True)


# ── LSTM Model ─────────────────────────────────────────────────────────────────

class LSTMModel(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.lstm = nn.LSTM(input_size, 128, num_layers=2, batch_first=True, dropout=0.2)
        self.fc   = nn.Sequential(nn.Linear(128, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])


def train_model(df):
    # Use all numeric columns, excluding label-encoded originals
    numeric_cols = [c for c in df.select_dtypes(include=[np.number]).columns
                    if not c.endswith("_original")]
    data   = df[numeric_cols].values
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(data)

    # Build sliding-window sequences of length 14
    X, y   = [], []
    window = 14
    for i in range(len(scaled) - window):
        X.append(scaled[i: i + window])
        y.append(scaled[i + window][numeric_cols.index("sales")])

    X = torch.tensor(np.array(X), dtype=torch.float32)
    y = torch.tensor(np.array(y), dtype=torch.float32)

    model     = LSTMModel(X.shape[2])
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=30)
    loss_fn   = nn.MSELoss()

    progress = st.progress(0)
    loss_log = []
    epochs   = 30

    for epoch in range(epochs):
        model.train()
        pred = model(X).squeeze()
        loss = loss_fn(pred, y)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        loss_log.append(loss.item())
        progress.progress((epoch + 1) / epochs)

    return model, scaler, numeric_cols, loss_log


def forecast(model, scaler, df, numeric_cols):
    """Generates a 30-day autoregressive forecast using the trained LSTM."""
    data      = df[numeric_cols].values
    scaled    = scaler.transform(data)
    window    = 14
    last      = scaled[-window:]
    seq       = torch.tensor(last, dtype=torch.float32).unsqueeze(0)
    sales_idx = numeric_cols.index("sales")
    preds     = []
    model.eval()

    for _ in range(30):
        with torch.no_grad():
            p = model(seq).item()

        # Inverse-scale only the sales column
        dummy = np.zeros((1, len(numeric_cols)))
        dummy[0, sales_idx] = p
        inv      = scaler.inverse_transform(dummy)
        real_val = max(0, inv[0, sales_idx])
        preds.append(real_val)

        # Slide the window one step forward
        new_row = last[-1:].copy()
        new_row[0, sales_idx] = p
        last = np.vstack([last[1:], new_row])
        seq  = torch.tensor(last, dtype=torch.float32).unsqueeze(0)

    return preds


# ── Forecast Display ───────────────────────────────────────────────────────────

def show_forecast(preds, last_date=None):
    st.markdown("---")
    st.markdown('<div class="section-label">AI Predictions</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">30-Day Sales Forecast</div>', unsafe_allow_html=True)

    last_date    = pd.to_datetime(last_date) if last_date else pd.Timestamp.today()
    future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=30)
    forecast_df  = pd.DataFrame({
        "Date":            future_dates,
        "Predicted Sales": [round(v, 2) for v in preds[:30]]
    }).set_index("Date")

    total_f   = forecast_df["Predicted Sales"].sum()
    avg_f     = forecast_df["Predicted Sales"].mean()
    peak_val  = forecast_df["Predicted Sales"].max()
    peak_date = forecast_df["Predicted Sales"].idxmax().strftime("%d %b")

    m_html = f"""
    <div style="display:grid;grid-template-columns:repeat(4,1fr);gap:1rem;margin-bottom:1.5rem;">
        <div class="forecast-metric"><div class="val">{fmt_number(total_f)}</div><div class="lbl">Total Forecast</div></div>
        <div class="forecast-metric"><div class="val">{fmt_number(avg_f)}</div><div class="lbl">Avg Daily Sales</div></div>
        <div class="forecast-metric"><div class="val">{fmt_number(peak_val)}</div><div class="lbl">Peak Day Sales</div></div>
        <div class="forecast-metric"><div class="val">{peak_date}</div><div class="lbl">Peak Date</div></div>
    </div>
    """
    st.markdown(m_html, unsafe_allow_html=True)

    # Bar chart — daily forecast
    st.markdown('<div class="chart-panel"><div class="chart-panel-title">📊 Daily Sales Forecast — Next 30 Days</div>', unsafe_allow_html=True)
    fig, ax    = plt.subplots(figsize=(8, 2.4))
    peak_idx   = forecast_df["Predicted Sales"].values.argmax()
    bar_colors = [ACCENT if i == peak_idx else ACCENT2 for i in range(30)]
    ax.bar(
        forecast_df.index.strftime("%d %b"),
        forecast_df["Predicted Sales"],
        color=bar_colors, edgecolor="none", width=0.7
    )
    apply_chart_style(ax, fig)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: fmt_number(x)))
    plt.xticks(rotation=45, fontsize=6.5)
    plt.tight_layout()
    st.pyplot(fig)
    st.markdown('</div>', unsafe_allow_html=True)

    # Trend line with confidence band
    st.markdown('<div class="chart-panel"><div class="chart-panel-title">📈 Forecast Trend with Confidence Band</div>', unsafe_allow_html=True)
    fig, ax = plt.subplots(figsize=(8, 2.2))
    vals    = forecast_df["Predicted Sales"].values
    std     = vals.std() * 0.3
    ax.fill_between(range(30), vals - std, vals + std, alpha=0.12, color=ACCENT2)
    ax.plot(range(30), vals, color=ACCENT2, linewidth=2)
    ax.scatter(range(30), vals, color=ACCENT, s=25, zorder=5)
    apply_chart_style(ax, fig)
    ax.set_xticks(range(0, 30, 3))
    ax.set_xticklabels(forecast_df.index[::3].strftime("%d %b"), fontsize=7, rotation=30)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: fmt_number(x)))
    plt.tight_layout()
    st.pyplot(fig)
    st.markdown('</div>', unsafe_allow_html=True)

    # Detailed table
    st.markdown('<div class="chart-panel"><div class="chart-panel-title">📋 Detailed Forecast Table</div>', unsafe_allow_html=True)
    display_df = forecast_df.copy()
    display_df.index = display_df.index.strftime("%Y-%m-%d")
    display_df["Predicted Sales"] = display_df["Predicted Sales"].apply(lambda x: f"{x:,.0f}")
    st.dataframe(display_df, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

    return forecast_df


# ── Main App ───────────────────────────────────────────────────────────────────

st.markdown("""
<div class="hero-header">
    <h1>📊 Sales Intelligence Dashboard</h1>
    <p>Upload your dataset · Rename columns · Explore insights · Get AI-powered 30-day sales forecasts</p>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### ℹ️ About")
    st.markdown("This dashboard uses an **LSTM neural network** to forecast sales based on historical patterns.")
    st.markdown("---")
    st.markdown("### 📂 Expected Columns")
    cols_info = {
        "date":         "required",
        "sales":        "required",
        "profit":       "optional",
        "revenue":      "optional",
        "category":     "optional",
        "sub_category": "optional",
        "product":      "optional",
        "city":         "optional",
        "quantity":     "optional",
        "discount":     "optional",
    }
    for col, status in cols_info.items():
        badge = "🔴" if status == "required" else "🟡"
        st.markdown(f"{badge} `{col}` — *{status}*")
    st.markdown("---")
    st.markdown("### 🔧 Column Renamer")
    st.markdown(
        "If your CSV uses different column names (e.g. `order_date` instead of `date`), "
        "use the **Column Renamer** section after uploading to map them to the expected names."
    )

st.markdown("""
<div class="upload-area">
    <h3>📂 Upload Your Sales CSV</h3>
    <p>Drag & drop or click below · Supports CSV files up to 200MB</p>
</div>
""", unsafe_allow_html=True)

file = st.file_uploader("Upload CSV", type=["csv"], label_visibility="collapsed")

if file:
    raw_df = load_data(file)

    # Step 1: Let the user rename columns before any validation
    raw_df = column_renamer(raw_df)

    # Step 2: Validate that required columns exist
    if check_columns(raw_df) is not None:

        # Show detected columns as pills
        detected = list(raw_df.columns)
        pills = "".join([
            f'<span class="pill{"  required" if c in ["date","sales"] else ""}">{c}</span>'
            for c in detected
        ])
        st.markdown(
            f'<div style="margin:0.5rem 0 0.2rem">'
            f'<span style="font-size:0.75rem;color:#64748b">Detected columns:</span></div>'
            f'<div class="pill-grid">{pills}</div>',
            unsafe_allow_html=True
        )

        col_btn, col_info = st.columns([1, 3])
        with col_btn:
            run = st.button("🚀 Run Full Analysis & Forecast")
        with col_info:
            st.markdown(
                '<p style="color:#64748b;font-size:0.8rem;padding-top:0.7rem">'
                'Cleans data → Engineers features → Trains LSTM → Generates 30-day forecast</p>',
                unsafe_allow_html=True
            )

        if run:

            # Step 3: Clean and engineer features
            with st.spinner("🔄 Cleaning data & engineering features..."):
                cleaned_df, encoders = clean_data(raw_df)
                processed_df = feature_engineering(cleaned_df)

            st.success(f"✅ Data ready — {len(processed_df):,} rows · {len(processed_df.columns)} features")

            # Step 4: Visualize
            visualize(processed_df, encoders)

            # Step 5: Train LSTM
            st.markdown("---")
            st.markdown('<div class="section-label">Model Training</div>', unsafe_allow_html=True)
            st.markdown('<div class="section-title">LSTM Neural Network</div>', unsafe_allow_html=True)

            with st.spinner("🤖 Training LSTM model (30 epochs)..."):
                model, scaler, numeric_cols, loss_log = train_model(processed_df)

            st.markdown('<div class="chart-panel"><div class="chart-panel-title">📉 Training Loss Curve</div>', unsafe_allow_html=True)
            fig, ax = plt.subplots(figsize=(6, 2.0))
            ax.plot(loss_log, color=ACCENT3, linewidth=1.8)
            ax.fill_between(range(len(loss_log)), loss_log, alpha=0.1, color=ACCENT3)
            apply_chart_style(ax, fig)
            ax.set_xlabel("Epoch"); ax.set_ylabel("MSE Loss")
            plt.tight_layout()
            st.pyplot(fig)
            st.markdown('</div>', unsafe_allow_html=True)

            st.success(f"✅ Model trained — final loss: {loss_log[-1]:.6f}")

            # Step 6: Generate forecast
            with st.spinner("🔮 Generating 30-day forecast..."):
                preds = forecast(model, scaler, processed_df, numeric_cols)

            last_date   = processed_df["date"].max()
            forecast_df = show_forecast(preds, last_date)

            # Step 7: Download forecast CSV
            st.download_button(
                label="📥 Download Forecast CSV",
                data=forecast_df.reset_index().to_csv(index=False),
                file_name=f"sales_forecast_{datetime.today().strftime('%Y%m%d')}.csv",
                mime="text/csv",
            )

            st.markdown("""
            <div style="text-align:center;padding:2rem 0 1rem;color:#334155;
                        font-size:0.8rem;font-family:'Space Mono',monospace;">
                Pipeline complete ✦ Sales Intelligence Dashboard
            </div>""", unsafe_allow_html=True)

else:
    st.markdown("""
    <div style="text-align:center;padding:3rem 0;color:#334155;">
        <div style="font-size:3rem;margin-bottom:1rem">📂</div>
        <div style="font-family:'Space Mono',monospace;font-size:0.85rem">
            No file uploaded yet — upload a CSV to get started
        </div>
    </div>
    """, unsafe_allow_html=True)