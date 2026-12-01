import pandas as pd


def standardize_psx_df(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Cleans and standardizes PSX Data Portal DataFrame into unified OHLCV schema."""
    if df.empty:
        return pd.DataFrame(columns=["ticker", "date", "open", "high", "low", "close", "volume"])

    clean = df.copy()
    clean["ticker"] = ticker.upper()
    clean["date"] = pd.to_datetime(clean["date"]).dt.date

    for col in ["open", "high", "low", "close"]:
        clean[col] = pd.to_numeric(clean[col], errors="coerce")

    clean["volume"] = pd.to_numeric(clean["volume"], errors="coerce").fillna(0).astype("int64")

    clean = clean.dropna(subset=["date", "close"])
    clean = clean[clean["close"] > 0]
    clean = clean.sort_values("date").drop_duplicates(subset=["ticker", "date"]).reset_index(drop=True)

    return clean[["ticker", "date", "open", "high", "low", "close", "volume"]]


def standardize_yf_df(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Flattens yfinance MultiIndex columns and standardizes into unified OHLCV schema."""
    if df.empty:
        return pd.DataFrame(columns=["ticker", "date", "open", "high", "low", "close", "volume"])

    clean = df.copy()

    if isinstance(clean.columns, pd.MultiIndex):
        clean.columns = clean.columns.get_level_values(0)

    clean = clean.reset_index()
    clean.columns = [str(c).lower() for c in clean.columns]

    if "datetime" in clean.columns and "date" not in clean.columns:
        clean = clean.rename(columns={"datetime": "date"})

    clean["ticker"] = ticker.upper()
    clean["date"] = pd.to_datetime(clean["date"]).dt.date

    for col in ["open", "high", "low", "close"]:
        clean[col] = pd.to_numeric(clean[col], errors="coerce")

    if "volume" in clean.columns:
        clean["volume"] = pd.to_numeric(clean["volume"], errors="coerce").fillna(0).astype("int64")
    else:
        clean["volume"] = 0

    clean = clean.dropna(subset=["date", "close"])
    clean = clean[clean["close"] > 0]
    clean = clean.sort_values("date").drop_duplicates(subset=["ticker", "date"]).reset_index(drop=True)

    return clean[["ticker", "date", "open", "high", "low", "close", "volume"]]