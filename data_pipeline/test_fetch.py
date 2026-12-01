import datetime
import requests
import pandas as pd
import yfinance as yf
from bs4 import BeautifulSoup

def fetch_psx_history(ticker: str, start_year: int = 2021) -> pd.DataFrame:
    """Fetches historical daily OHLCV data directly from PSX Data Portal."""
    url = "https://dps.psx.com.pk/historical"
    current_year = datetime.date.today().year
    all_rows = []

    for year in range(start_year, current_year + 1):
        for month in range(1, 13):
            if year == current_year and month > datetime.date.today().month:
                break
            payload = {"month": month, "year": year, "symbol": ticker}
            resp = requests.post(url, data=payload, timeout=15)
            soup = BeautifulSoup(resp.text, "html.parser")
            table = soup.find("table")
            if not table:
                continue
            for tr in table.find_all("tr")[1:]:
                cols = [td.get_text(strip=True).replace(",", "") for td in tr.find_all("td")]
                if len(cols) >= 6:
                    all_rows.append({
                        "date": cols[0],
                        "open": float(cols[1]),
                        "high": float(cols[2]),
                        "low": float(cols[3]),
                        "close": float(cols[4]),
                        "volume": int(float(cols[5])),
                        "ticker": ticker
                    })

    df = pd.DataFrame(all_rows)
    if not df.empty:
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date").drop_duplicates(subset=["date"]).reset_index(drop=True)
    return df

if __name__ == "__main__":
    print("Fetching PSX data for MEBL (Meezan Bank)...")
    mebl_df = fetch_psx_history("MEBL", start_year=2025)
    print("MEBL Shape:", mebl_df.shape)
    print(mebl_df.head())

    print("\nFetching USD/PKR exchange rate via yfinance...")
    fx_df = yf.download("PKR=X", start="2025-01-01", progress=False)
    print("USD/PKR Shape:", fx_df.shape)
    print(fx_df.head())