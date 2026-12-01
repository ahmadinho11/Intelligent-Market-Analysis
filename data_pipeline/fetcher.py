import time
import pandas as pd
import yfinance as yf
from data_pipeline.cleaner import standardize_yf_df

ASSET_UNIVERSE = [
    {"ticker": "MEBL", "yf_symbol": "MEBL.KA", "name": "Meezan Bank Limited", "market": "PSX", "sector": "Banking", "is_shariah": True},
    {"ticker": "BAFL", "yf_symbol": "BAFL.KA", "name": "Bank Alfalah Limited", "market": "PSX", "sector": "Banking", "is_shariah": False},
    {"ticker": "ABL",  "yf_symbol": "ABL.KA",  "name": "Allied Bank Limited", "market": "PSX", "sector": "Banking", "is_shariah": False},
    {"ticker": "SYS",  "yf_symbol": "SYS.KA",  "name": "Systems Limited", "market": "PSX", "sector": "Technology", "is_shariah": True},
    {"ticker": "LUCK", "yf_symbol": "LUCK.KA", "name": "Lucky Cement Limited", "market": "PSX", "sector": "Cement", "is_shariah": True},
    {"ticker": "OGDC", "yf_symbol": "OGDC.KA", "name": "Oil & Gas Development Co", "market": "PSX", "sector": "Energy", "is_shariah": True},
    {"ticker": "PSO",  "yf_symbol": "PSO.KA",  "name": "Pakistan State Oil", "market": "PSX", "sector": "Energy", "is_shariah": True},
    {"ticker": "EFERT", "yf_symbol": "EFERT.KA", "name": "Engro Fertilizers Limited", "market": "PSX", "sector": "Fertilizer", "is_shariah": True},
    {"ticker": "PKR=X", "yf_symbol": "PKR=X",  "name": "USD / PKR Exchange Rate", "market": "FX", "sector": "Currency", "is_shariah": True},
]


def fetch_asset_history(
    yf_symbol: str,
    clean_ticker: str,
    start_date: str = "2021-01-01",
    max_retries: int = 3,
) -> pd.DataFrame:
    """Fetches historical OHLCV data with automatic retries on network timeouts."""
    for attempt in range(1, max_retries + 1):
        try:
            raw_df = yf.download(
                yf_symbol,
                start=start_date,
                progress=False,
                multi_level_index=False,
                auto_adjust=True,
                timeout=30,
            )
            cleaned = standardize_yf_df(raw_df, clean_ticker)
            if not cleaned.empty:
                return cleaned
            print(f"  [Attempt {attempt}/{max_retries}] Empty response for {yf_symbol}, retrying...")
        except Exception as exc:
            print(f"  [Attempt {attempt}/{max_retries}] Network error for {yf_symbol}: {exc}")
        time.sleep(2 * attempt)

    return pd.DataFrame(columns=["ticker", "date", "open", "high", "low", "close", "volume"])


def fetch_all_assets(start_year: int = 2021) -> pd.DataFrame:
    """Fetches and combines standardized historical data for all assets in ASSET_UNIVERSE."""
    start_date = f"{start_year}-01-01"
    frames = []

    for asset in ASSET_UNIVERSE:
        ticker = asset["ticker"]
        yf_symbol = asset["yf_symbol"]
        print(f"Fetching {ticker} ({asset['name']}) via {yf_symbol}...")
        df = fetch_asset_history(yf_symbol, ticker, start_date=start_date)
        print(f"  -> {len(df)} clean trading days loaded.")
        if not df.empty:
            frames.append(df)
        time.sleep(0.5)

    if not frames:
        raise RuntimeError("No data fetched for any ticker. Check internet connection.")

    return pd.concat(frames, ignore_index=True)