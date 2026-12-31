from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sqlalchemy import select

from backend.database import SessionLocal
from backend.models import Asset, RiskMetric
from ml_engine.features import build_feature_matrix
from ml_engine.risk import compute_drawdown_series


ASSETS_DIR = Path("assets")
DARK_TEMPLATE = "plotly_dark"


def load_persisted_risk_metrics(shariah_only: bool = False) -> pd.DataFrame:
    """Loads persisted risk_metrics joined with asset metadata from PostgreSQL market_db."""
    stmt = (
        select(
            RiskMetric.ticker,
            RiskMetric.as_of_date,
            RiskMetric.annual_return,
            RiskMetric.annual_volatility,
            RiskMetric.sharpe_ratio,
            RiskMetric.sortino_ratio,
            RiskMetric.hist_var_95,
            RiskMetric.cvar_95,
            RiskMetric.max_drawdown,
            RiskMetric.market_beta,
            Asset.sector,
            Asset.is_shariah,
        )
        .join(Asset, RiskMetric.ticker == Asset.ticker)
        .order_by(RiskMetric.sharpe_ratio.desc())
    )
    if shariah_only:
        stmt = stmt.where(Asset.is_shariah.is_(True))

    with SessionLocal() as db:
        rows = db.execute(stmt).all()

    return pd.DataFrame(rows)


def plot_technical_overlay(features_df: pd.DataFrame, ticker: str = "MEBL") -> Path:
    """Generates interactive Bollinger Bands + SMA(50) + RSI(14) dark-mode chart."""
    df = features_df[features_df["ticker"] == ticker].sort_values("price_date").copy()

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        row_heights=[0.70, 0.30],
        subplot_titles=(f"{ticker} Price, Bollinger Bands (20, 2σ) & SMA 50", "Wilder's RSI (14)"),
    )

    # Bollinger Band shaded channel
    fig.add_trace(
        go.Scatter(
            x=df["price_date"],
            y=df["bb_upper"],
            line=dict(color="rgba(0, 212, 255, 0.35)", width=1),
            name="BB Upper",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=df["price_date"],
            y=df["bb_lower"],
            line=dict(color="rgba(0, 212, 255, 0.35)", width=1),
            fill="tonexty",
            fillcolor="rgba(0, 212, 255, 0.08)",
            name="BB Lower",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=df["price_date"],
            y=df["sma_50"],
            line=dict(color="#f59e0b", width=1.6, dash="dot"),
            name="SMA 50",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=df["price_date"],
            y=df["close"],
            line=dict(color="#e2e8f0", width=1.8),
            name="Close",
        ),
        row=1,
        col=1,
    )

    # RSI(14) Panel
    fig.add_trace(
        go.Scatter(
            x=df["price_date"],
            y=df["rsi_14"],
            line=dict(color="#a855f7", width=1.6),
            name="RSI 14",
        ),
        row=2,
        col=1,
    )
    fig.add_hline(y=70, line_dash="dash", line_color="#ef4444", opacity=0.7, row=2, col=1)
    fig.add_hline(y=30, line_dash="dash", line_color="#22c55e", opacity=0.7, row=2, col=1)

    fig.update_layout(
        template=DARK_TEMPLATE,
        height=720,
        title=f"{ticker} Technical Overlay — Bollinger Bands & RSI (2021–2026)",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=50, r=30, t=80, b=40),
    )
    fig.update_yaxes(title_text="Price (PKR)", row=1, col=1)
    fig.update_yaxes(title_text="RSI", range=[0, 100], row=2, col=1)

    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = ASSETS_DIR / "04_technical_overlay.html"
    fig.write_html(out_path)
    return out_path


def plot_drawdown_underwater(
    features_df: pd.DataFrame,
    tickers: list[str] | None = None,
) -> Path:
    """Generates interactive underwater drawdown curves (%) across selected PSX assets."""
    selected = tickers or ["MEBL", "EFERT", "SYS", "LUCK", "PSO"]
    fig = go.Figure()

    for ticker in selected:
        sub = features_df[features_df["ticker"] == ticker].sort_values("price_date")
        if sub.empty:
            continue
        dd_df = compute_drawdown_series(sub["close"])
        fig.add_trace(
            go.Scatter(
                x=sub["price_date"],
                y=dd_df["drawdown"] * 100.0,
                mode="lines",
                name=ticker,
                hovertemplate="%{x|%Y-%m-%d}: %{y:.2f}%<extra>" + ticker + "</extra>",
            )
        )

    fig.update_layout(
        template=DARK_TEMPLATE,
        height=540,
        title="PSX Underwater Drawdown Curves (% Below Running Peak)",
        yaxis_title="Drawdown (%)",
        xaxis_title="Date",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=50, r=30, t=70, b=40),
    )
    fig.add_hline(y=0, line_color="#64748b", line_width=1)


    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = ASSETS_DIR / "05_drawdown_underwater.html"
    fig.write_html(out_path)
    return out_path


def plot_risk_return_var(risk_df: pd.DataFrame) -> Path:
    """Generates Risk-Return scatter plot sized by 95% Historical VaR and colored by Sharpe Ratio."""
    df = risk_df.copy()
    df["var_95_abs_pct"] = df["hist_var_95"].abs() * 100.0
    df["ann_ret_pct"] = df["annual_return"] * 100.0
    df["ann_vol_pct"] = df["annual_volatility"] * 100.0
    df["shariah_label"] = df["is_shariah"].map(
        {True: "KMI-30 Shariah", False: "Conventional", None: "FX Benchmark"}
    ).fillna("FX Benchmark")

    fig = go.Figure(
        data=go.Scatter(
            x=df["ann_vol_pct"],
            y=df["ann_ret_pct"],
            mode="markers+text",
            text=df["ticker"],
            textposition="top center",
            marker=dict(
                size=df["var_95_abs_pct"] * 14.0,
                color=df["sharpe_ratio"],
                colorscale="Plasma",
                showscale=True,
                colorbar=dict(title="Sharpe Ratio"),
                line=dict(color="#e2e8f0", width=1),
            ),
            customdata=df[["sector", "shariah_label", "var_95_abs_pct", "market_beta", "sharpe_ratio"]],
            hovertemplate=(
                "<b>%{text}</b> (%{customdata[0]} | %{customdata[1]})<br>"
                "Annual Return: %{y:.2f}%<br>"
                "Annual Volatility: %{x:.2f}%<br>"
                "Daily 95% VaR: -%{customdata[2]:.2f}%<br>"
                "Sharpe Ratio: %{customdata[4]:.3f}<br>"
                "Market Beta: %{customdata[3]:.3f}<extra></extra>"
            ),
        )
    )

    fig.update_layout(
        template=DARK_TEMPLATE,
        height=560,
        title="PSX & FX Risk-Return Frontier (Bubble Size = Daily 95% Historical VaR)",
        xaxis_title="Annualized Volatility (%)",
        yaxis_title="Annualized Return (%)",
        margin=dict(l=50, r=40, t=70, b=50),
    )

    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = ASSETS_DIR / "06_risk_return_var.html"
    fig.write_html(out_path)
    return out_path


def generate_all_quant_visuals(ticker: str = "MEBL") -> list[Path]:
    """Generates all three Phase 2 interactive Plotly HTML dashboards in assets/."""
    features_df = build_feature_matrix()
    risk_df = load_persisted_risk_metrics()

    if risk_df.empty:
        raise RuntimeError("risk_metrics table is empty. Run `python -m ml_engine.risk` first.")

    paths = [
        plot_technical_overlay(features_df, ticker=ticker),
        plot_drawdown_underwater(features_df),
        plot_risk_return_var(risk_df),
    ]
    return paths


if __name__ == "__main__":
    generated = generate_all_quant_visuals(ticker="MEBL")
    print("Generated Phase 2 Interactive Plotly Dashboards:")
    for path in generated:
        print(f"  - {path}")
