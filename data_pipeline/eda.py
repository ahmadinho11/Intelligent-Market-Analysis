import os
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from data_pipeline.fetcher import fetch_all_assets

DATA_PATH = "data/raw_market_data.csv"


def run_eda():
    os.makedirs("data", exist_ok=True)
    os.makedirs("assets", exist_ok=True)

    if not os.path.exists(DATA_PATH):
        df = fetch_all_assets(start_year=2021)
        df.to_csv(DATA_PATH, index=False)
        print(f"\nSaved {len(df)} total rows to {DATA_PATH}")
    else:
        df = pd.read_csv(DATA_PATH)
        print(f"Loaded {len(df)} rows from cache ({DATA_PATH})")

    df["date"] = pd.to_datetime(df["date"])

    prices = df.pivot(index="date", columns="ticker", values="close").sort_index()
    prices_ffill = prices.ffill().dropna()

    # Chart 1: Normalized Performance (Base = 100)
    norm_prices = (prices_ffill / prices_ffill.iloc[0]) * 100
    fig1 = px.line(
        norm_prices,
        title="5-Year Cumulative Growth (Normalized Base = 100)",
        labels={"value": "Normalized Value (Base 100)", "date": "Date", "ticker": "Asset"},
        template="plotly_dark",
    )
    fig1.write_html("assets/01_normalized_growth.html")

    # Chart 2: Daily Log Returns Distribution
    log_returns = np.log(prices_ffill / prices_ffill.shift(1)).dropna()
    subset = log_returns[["MEBL", "SYS", "OGDC"]].melt(var_name="Ticker", value_name="Log Return")
    fig2 = px.histogram(
        subset,
        x="Log Return",
        color="Ticker",
        barmode="overlay",
        nbins=80,
        opacity=0.65,
        title="Daily Log Return Distributions (Volatility Comparison)",
        template="plotly_dark",
    )
    fig2.write_html("assets/02_return_distributions.html")

    # Chart 3: Cross-Asset Correlation Heatmap
    corr = log_returns.corr().round(2)
    fig3 = go.Figure(
        data=go.Heatmap(
            z=corr.values,
            x=corr.columns,
            y=corr.index,
            colorscale="RdBu",
            zmid=0,
            text=corr.values,
            texttemplate="%{text}",
        )
    )
    fig3.update_layout(
        title="Cross-Asset Daily Return Correlation Matrix (PSX + USD/PKR)",
        template="plotly_dark",
    )
    fig3.write_html("assets/03_correlation_heatmap.html")

    print("\nEDA Summary Stats (Annualized Return & Volatility):")
    ann_return = log_returns.mean() * 252 * 100
    ann_vol = log_returns.std() * np.sqrt(252) * 100
    summary = pd.DataFrame({
        "Annual Return (%)": ann_return.round(2),
        "Annual Volatility (%)": ann_vol.round(2),
    })
    print(summary)
    print("\nSaved interactive HTML charts inside assets/ folder!")


if __name__ == "__main__":
    run_eda()