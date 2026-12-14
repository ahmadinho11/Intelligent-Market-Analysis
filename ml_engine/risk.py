import numpy as np
import pandas as pd
from scipy.stats import norm

from backend.database import SessionLocal
from ml_engine.features import load_price_history


PSX_EQUITY_TICKERS = ["MEBL", "BAFL", "ABL", "SYS", "LUCK", "OGDC", "PSO", "EFERT"]


def compute_drawdown_series(close: pd.Series) -> pd.DataFrame:
    """Computes running peak, percentage drawdown, and drawdown duration in trading days."""
    running_peak = close.cummax()
    drawdown = (close / running_peak) - 1.0

    is_underwater = drawdown < 0
    duration = pd.Series(0, index=close.index, dtype=int)
    current_streak = 0
    for idx, underwater in zip(close.index, is_underwater):
        if underwater:
            current_streak += 1
        else:
            current_streak = 0
        duration.loc[idx] = current_streak

    return pd.DataFrame(
        {
            "running_peak": running_peak,
            "drawdown": drawdown,
            "dd_duration_days": duration,
        },
        index=close.index,
    )


def compute_asset_risk_metrics(
    df: pd.DataFrame,
    risk_free_rate: float = 0.12,
    trading_days: int = 252,
) -> pd.DataFrame:
    """
    Computes Historical & Parametric VaR (95%/99%), CVaR (95%/99%),
    Maximum Drawdown, Sharpe, Sortino, and PSX Market Beta per ticker.
    """
    if df.empty:
        return pd.DataFrame()

    data = df.sort_values(["ticker", "price_date"]).copy()
    data["simple_return"] = data.groupby("ticker", group_keys=False)["close"].pct_change()

    # Build equal-weighted PSX equity market benchmark return series
    psx_subset = data[data["ticker"].isin(PSX_EQUITY_TICKERS)].dropna(subset=["simple_return"])
    market_ret = (
        psx_subset.groupby("price_date")["simple_return"]
        .mean()
        .rename("market_return")
    )

    daily_rf = (1.0 + risk_free_rate) ** (1.0 / trading_days) - 1.0
    z_95 = norm.ppf(0.05)
    z_99 = norm.ppf(0.01)

    records = []
    for ticker, group in data.groupby("ticker"):
        group = group.sort_values("price_date").copy()
        rets = group["simple_return"].dropna()
        if rets.empty:
            continue

        mu_daily = float(rets.mean())
        sigma_daily = float(rets.std(ddof=1))

        # Annualized Return & Volatility
        n_days = len(rets)
        total_return = float(group["close"].iloc[-1] / group["close"].iloc[0] - 1.0)
        annual_return = float((1.0 + total_return) ** (trading_days / n_days) - 1.0)
        annual_vol = float(sigma_daily * np.sqrt(trading_days))

        # Sharpe & Sortino Ratios
        excess_daily = rets - daily_rf
        sharpe = (
            float((excess_daily.mean() / sigma_daily) * np.sqrt(trading_days))
            if sigma_daily > 0
            else np.nan
        )

        downside_diff = np.minimum(rets - daily_rf, 0.0)
        downside_dev = float(np.sqrt(np.mean(downside_diff ** 2)))
        sortino = (
            float((excess_daily.mean() / downside_dev) * np.sqrt(trading_days))
            if downside_dev > 0
            else np.nan
        )

        # Historical VaR & CVaR (Expected Shortfall)
        hist_var_95 = float(np.percentile(rets, 5))
        hist_var_99 = float(np.percentile(rets, 1))
        cvar_95 = float(rets[rets <= hist_var_95].mean())
        cvar_99 = float(rets[rets <= hist_var_99].mean())

        # Parametric (Gaussian) VaR
        param_var_95 = float(mu_daily + z_95 * sigma_daily)
        param_var_99 = float(mu_daily + z_99 * sigma_daily)

        # Maximum Drawdown & Max Underwater Streak
        dd_df = compute_drawdown_series(group["close"])
        max_drawdown = float(dd_df["drawdown"].min())
        max_dd_duration = int(dd_df["dd_duration_days"].max())

        # Market Beta vs Equal-Weighted PSX Equity Benchmark
        aligned = (
            group[["price_date", "simple_return"]]
            .dropna()
            .merge(market_ret.reset_index(), on="price_date", how="inner")
        )
        if len(aligned) > 1 and aligned["market_return"].var(ddof=1) > 0:
            cov_im = aligned["simple_return"].cov(aligned["market_return"])
            var_m = aligned["market_return"].var(ddof=1)
            market_beta = float(cov_im / var_m)
        else:
            market_beta = np.nan

        records.append(
            {
                "ticker": ticker,
                "sector": group["sector"].iloc[0],
                "is_shariah": group["is_shariah"].iloc[0],
                "as_of_date": group["price_date"].iloc[-1].date(),
                "observations": n_days,
                "annual_return": annual_return,
                "annual_volatility": annual_vol,
                "sharpe_ratio": sharpe,
                "sortino_ratio": sortino,
                "hist_var_95": hist_var_95,
                "hist_var_99": hist_var_99,
                "param_var_95": param_var_95,
                "param_var_99": param_var_99,
                "cvar_95": cvar_95,
                "cvar_99": cvar_99,
                "max_drawdown": max_drawdown,
                "max_dd_duration_days": max_dd_duration,
                "market_beta": market_beta,
            }
        )

    return pd.DataFrame(records).sort_values("sharpe_ratio", ascending=False).reset_index(drop=True)


def run_risk_analysis(
    tickers: list[str] | None = None,
    shariah_only: bool = False,
    risk_free_rate: float = 0.12,
) -> pd.DataFrame:
    """Loads PostgreSQL price history and computes full downside risk & beta metrics."""
    with SessionLocal() as db:
        raw_df = load_price_history(db, tickers=tickers, shariah_only=shariah_only)
    return compute_asset_risk_metrics(raw_df, risk_free_rate=risk_free_rate)


if __name__ == "__main__":
    risk_df = run_risk_analysis()
    display_cols = [
        "ticker", "annual_return", "annual_volatility", "sharpe_ratio",
        "sortino_ratio", "hist_var_95", "cvar_95", "max_drawdown", "market_beta",
    ]
    print("PSX & FX Downside Risk, Tail-Risk & Market Beta Summary (2021-2026):")
    print(risk_df[display_cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
