import numpy as np
import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.database import SessionLocal
from backend.models import Asset, DailyPrice


def load_price_history(
    db: Session,
    tickers: list[str] | None = None,
    shariah_only: bool = False,
) -> pd.DataFrame:
    """Fetches sorted OHLCV price history from PostgreSQL market_db."""
    stmt = (
        select(
            DailyPrice.ticker,
            DailyPrice.price_date,
            DailyPrice.open,
            DailyPrice.high,
            DailyPrice.low,
            DailyPrice.close,
            DailyPrice.volume,
            Asset.sector,
            Asset.is_shariah,
        )
        .join(Asset, DailyPrice.ticker == Asset.ticker)
        .order_by(DailyPrice.ticker.asc(), DailyPrice.price_date.asc())
    )

    if tickers:
        stmt = stmt.where(DailyPrice.ticker.in_(tickers))
    if shariah_only:
        stmt = stmt.where(Asset.is_shariah.is_(True))

    rows = db.execute(stmt).all()
    if not rows:
        return pd.DataFrame(
            columns=[
                "ticker", "price_date", "open", "high", "low",
                "close", "volume", "sector", "is_shariah",
            ]
        )

    df = pd.DataFrame(rows)
    df["price_date"] = pd.to_datetime(df["price_date"])
    return df


def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Computes causal SMA, EMA, RSI(14), MACD(12,26,9), and Bollinger Bands(20,2) per ticker."""
    if df.empty:
        return df.copy()

    out = df.sort_values(["ticker", "price_date"]).copy()
    grouped_close = out.groupby("ticker", group_keys=False)["close"]

    out["sma_20"] = grouped_close.transform(lambda s: s.rolling(20, min_periods=20).mean())
    out["sma_50"] = grouped_close.transform(lambda s: s.rolling(50, min_periods=50).mean())
    out["sma_200"] = grouped_close.transform(lambda s: s.rolling(200, min_periods=200).mean())

    out["ema_12"] = grouped_close.transform(lambda s: s.ewm(span=12, adjust=False).mean())
    out["ema_26"] = grouped_close.transform(lambda s: s.ewm(span=26, adjust=False).mean())
    out["macd"] = out["ema_12"] - out["ema_26"]
    out["macd_signal"] = out.groupby("ticker", group_keys=False)["macd"].transform(
        lambda s: s.ewm(span=9, adjust=False).mean()
    )
    out["macd_hist"] = out["macd"] - out["macd_signal"]

    def _calc_rsi(close: pd.Series, period: int = 14) -> pd.Series:
        delta = close.diff()
        gain = delta.clip(lower=0.0)
        loss = -delta.clip(upper=0.0)
        avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
        avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
        rs = avg_gain / avg_loss.replace(0.0, np.nan)
        rsi = 100.0 - (100.0 / (1.0 + rs))
        rsi = np.where((avg_loss == 0) & (avg_gain > 0), 100.0, rsi)
        rsi = np.where((avg_gain == 0) & (avg_loss == 0), 50.0, rsi)
        return pd.Series(rsi, index=close.index)

    out["rsi_14"] = grouped_close.transform(_calc_rsi)

    bb_std = grouped_close.transform(lambda s: s.rolling(20, min_periods=20).std())
    out["bb_mid"] = out["sma_20"]
    out["bb_upper"] = out["bb_mid"] + (2.0 * bb_std)
    out["bb_lower"] = out["bb_mid"] - (2.0 * bb_std)
    band_width = (out["bb_upper"] - out["bb_lower"]).replace(0.0, np.nan)
    out["bb_pct_b"] = (out["close"] - out["bb_lower"]) / band_width

    return out


def add_return_and_volatility_features(
    df: pd.DataFrame,
    fx_df: pd.DataFrame | None = None,
    fx_window: int = 63,
) -> pd.DataFrame:
    """Adds causal simple/log returns, lagged returns, rolling annualized volatility, and PKR=X FX beta."""
    if df.empty:
        return df.copy()

    out = df.sort_values(["ticker", "price_date"]).copy()
    grouped_close = out.groupby("ticker", group_keys=False)["close"]

    out["simple_return"] = grouped_close.pct_change()
    out["log_return"] = grouped_close.transform(lambda s: np.log(s / s.shift(1)))

    grouped_ret = out.groupby("ticker", group_keys=False)["log_return"]

    out["log_ret_lag_1"] = grouped_ret.shift(1)
    out["log_ret_5d"] = grouped_ret.transform(lambda s: s.rolling(5, min_periods=5).sum())
    out["log_ret_21d"] = grouped_ret.transform(lambda s: s.rolling(21, min_periods=21).sum())

    out["vol_21d"] = grouped_ret.transform(
        lambda s: s.rolling(21, min_periods=21).std() * np.sqrt(252)
    )
    out["vol_63d"] = grouped_ret.transform(
        lambda s: s.rolling(63, min_periods=63).std() * np.sqrt(252)
    )

    if fx_df is not None and not fx_df.empty:
        fx_series = fx_df.sort_values("price_date").copy()
        if "log_return" not in fx_series.columns:
            fx_series["log_return"] = np.log(fx_series["close"] / fx_series["close"].shift(1))
        fx_lookup = fx_series[["price_date", "log_return"]].rename(
            columns={"log_return": "_fx_log_ret"}
        )
    else:
        fx_lookup = out[out["ticker"] == "PKR=X"][["price_date", "log_return"]].rename(
            columns={"log_return": "_fx_log_ret"}
        )

    if not fx_lookup.empty:
        out = out.merge(fx_lookup.drop_duplicates("price_date"), on="price_date", how="left")
        fx_var = out.groupby("ticker", group_keys=False)["_fx_log_ret"].transform(
            lambda s: s.rolling(fx_window, min_periods=fx_window).var()
        )

        def _rolling_fx_cov(group: pd.DataFrame) -> pd.Series:
            return group["log_return"].rolling(fx_window, min_periods=fx_window).cov(
                group["_fx_log_ret"]
            )

        def _rolling_fx_corr(group: pd.DataFrame) -> pd.Series:
            return group["log_return"].rolling(fx_window, min_periods=fx_window).corr(
                group["_fx_log_ret"]
            )

        fx_cov = out.groupby("ticker", group_keys=False).apply(_rolling_fx_cov, include_groups=False)
        out["fx_corr_63d"] = out.groupby("ticker", group_keys=False).apply(
            _rolling_fx_corr, include_groups=False
        )
        out["fx_beta_63d"] = fx_cov / fx_var.replace(0.0, np.nan)
        out.drop(columns=["_fx_log_ret"], inplace=True)
    else:
        out["fx_corr_63d"] = np.nan
        out["fx_beta_63d"] = np.nan

    return out


def build_feature_matrix(
    tickers: list[str] | None = None,
    shariah_only: bool = False,
) -> pd.DataFrame:
    """Loads PostgreSQL prices and builds the full technical + return/volatility/FX feature matrix."""
    with SessionLocal() as db:
        raw_df = load_price_history(db, tickers=tickers, shariah_only=shariah_only)
        fx_df = load_price_history(db, tickers=["PKR=X"], shariah_only=False)

    enriched = add_technical_indicators(raw_df)
    return add_return_and_volatility_features(enriched, fx_df=fx_df)


if __name__ == "__main__":
    features_df = build_feature_matrix()
    latest = features_df.groupby("ticker", as_index=False).last()
    cols = [
        "ticker", "price_date", "close", "log_return",
        "log_ret_21d", "vol_21d", "vol_63d", "fx_corr_63d", "fx_beta_63d",
    ]
    print(f"Total feature rows computed: {len(features_df)} | Columns: {len(features_df.columns)}")
    print("\nLatest Return, Volatility & FX Sensitivity Snapshot:")
    print(latest[cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
