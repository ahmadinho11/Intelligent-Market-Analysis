import pandas as pd


def adjust_unadjusted_splits(
    df: pd.DataFrame,
    min_ratio: float = 0.80,
    max_ratio: float = 1.25,
) -> pd.DataFrame:
    """
    Smooths unadjusted corporate actions (stock splits, bonus issues, or partial
    Yahoo Finance pre-adjustments) on PSX equities. Since PSX daily circuit breakers
    cap real single-day moves at +/-10%, any single-day close[t]/close[t-1] ratio
    outside [0.80, 1.25] is a mechanical corporate action and scales prior OHLCV
    history continuously to match current share units.
    """
    if df.empty or len(df) < 2:
        return df

    df = df.sort_values("date").reset_index(drop=True).copy()

    for idx in range(1, len(df)):
        prev_close = df.loc[idx - 1, "close"]
        curr_close = df.loc[idx, "close"]
        if pd.isna(prev_close) or pd.isna(curr_close) or prev_close <= 0:
            continue

        ratio = curr_close / prev_close
        if ratio < min_ratio or ratio > max_ratio:
            pre_mask = df.index < idx
            for col in ["open", "high", "low", "close"]:
                df.loc[pre_mask, col] = df.loc[pre_mask, col] * ratio
            df.loc[pre_mask, "volume"] = (df.loc[pre_mask, "volume"] / ratio).round()

    return df


def standardize_yf_df(raw_df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Standardizes raw yfinance OHLCV data into a clean 7-column schema."""
    expected_cols = ["ticker", "date", "open", "high", "low", "close", "volume"]
    if raw_df is None or raw_df.empty:
        return pd.DataFrame(columns=expected_cols)

    df = raw_df.copy()

    # Flatten MultiIndex columns if present
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df.reset_index()
    df.columns = [str(c).strip().lower() for c in df.columns]

    if "date" not in df.columns and "index" in df.columns:
        df = df.rename(columns={"index": "date"})

    df["ticker"] = ticker

    for col in ["open", "high", "low", "close"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["volume"] = pd.to_numeric(df.get("volume", 0), errors="coerce").fillna(0)
    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.tz_localize(None)

    df = df.dropna(subset=["date", "close"])
    df = df[df["close"] > 0]
    df = df.sort_values("date").drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)

    # Smooth out all unadjusted corporate splits, bonus issues, and feed jumps
    df = adjust_unadjusted_splits(df)

    return df[expected_cols]