import os
import pandas as pd
from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session

from backend.database import Base, SessionLocal, engine
from backend.models import Asset, DailyPrice
from data_pipeline.fetcher import ASSET_UNIVERSE, fetch_all_assets

ASSET_METADATA = [
    {"ticker": "MEBL", "yf_symbol": "MEBL.KA", "name": "Meezan Bank Limited", "sector": "Banking", "market": "PSX", "is_shariah": True},
    {"ticker": "BAFL", "yf_symbol": "BAFL.KA", "name": "Bank Alfalah Limited", "sector": "Banking", "market": "PSX", "is_shariah": False},
    {"ticker": "ABL", "yf_symbol": "ABL.KA", "name": "Allied Bank Limited", "sector": "Banking", "market": "PSX", "is_shariah": False},
    {"ticker": "SYS", "yf_symbol": "SYS.KA", "name": "Systems Limited", "sector": "Technology", "market": "PSX", "is_shariah": True},
    {"ticker": "LUCK", "yf_symbol": "LUCK.KA", "name": "Lucky Cement Limited", "sector": "Cement", "market": "PSX", "is_shariah": True},
    {"ticker": "OGDC", "yf_symbol": "OGDC.KA", "name": "Oil & Gas Development Company", "sector": "Energy", "market": "PSX", "is_shariah": True},
    {"ticker": "PSO", "yf_symbol": "PSO.KA", "name": "Pakistan State Oil", "sector": "Energy", "market": "PSX", "is_shariah": True},
    {"ticker": "EFERT", "yf_symbol": "EFERT.KA", "name": "Engro Fertilizers Limited", "sector": "Fertilizer", "market": "PSX", "is_shariah": True},
    {"ticker": "PKR=X", "yf_symbol": "PKR=X", "name": "USD / PKR Exchange Rate", "sector": "Currency", "market": "FX", "is_shariah": None},
]


def upsert_assets(db: Session) -> int:
    """Idempotently upserts asset metadata into the assets table."""
    stmt = pg_insert(Asset.__table__).values(ASSET_METADATA)
    upsert_stmt = stmt.on_conflict_do_update(
        index_elements=["ticker"],
        set_={
            "yf_symbol": stmt.excluded.yf_symbol,
            "name": stmt.excluded.name,
            "sector": stmt.excluded.sector,
            "market": stmt.excluded.market,
            "is_shariah": stmt.excluded.is_shariah,
        },
    )
    db.execute(upsert_stmt)
    db.commit()
    return len(ASSET_METADATA)


def upsert_daily_prices(db: Session, df: pd.DataFrame, batch_size: int = 1000) -> int:
    """Batch-upserts cleaned OHLCV records into daily_prices without duplicates."""
    if df.empty:
        return 0

    clean_df = df.copy()
    clean_df["price_date"] = pd.to_datetime(clean_df["date"]).dt.date
    clean_df = clean_df.drop_duplicates(subset=["ticker", "price_date"], keep="last")

    records = [
        {
            "ticker": str(row.ticker),
            "price_date": row.price_date,
            "open": float(row.open),
            "high": float(row.high),
            "low": float(row.low),
            "close": float(row.close),
            "volume": int(row.volume),
        }
        for row in clean_df.itertuples(index=False)
    ]

    for start in range(0, len(records), batch_size):
        chunk = records[start : start + batch_size]
        stmt = pg_insert(DailyPrice.__table__).values(chunk)
        upsert_stmt = stmt.on_conflict_do_update(
            constraint="uq_daily_prices_ticker_date",
            set_={
                "open": stmt.excluded.open,
                "high": stmt.excluded.high,
                "low": stmt.excluded.low,
                "close": stmt.excluded.close,
                "volume": stmt.excluded.volume,
            },
        )
        db.execute(upsert_stmt)

    db.commit()
    return len(records)


def run_ingestion(csv_cache_path: str = "data/raw_market_data.csv", force_refresh: bool = False) -> None:
    """Orchestrates metadata seeding, data loading, and PostgreSQL batch upserts."""
    Base.metadata.create_all(bind=engine)

    if not force_refresh and os.path.exists(csv_cache_path):
        print(f"Loading cleaned market dataset from {csv_cache_path}...")
        market_df = pd.read_csv(csv_cache_path)
    else:
        print("Fetching fresh historical market data from Yahoo Finance...")
        market_df = fetch_all_assets(start_year=2021)
        os.makedirs(os.path.dirname(csv_cache_path), exist_ok=True)
        market_df.to_csv(csv_cache_path, index=False)

    with SessionLocal() as db:
        asset_count = upsert_assets(db)
        price_count = upsert_daily_prices(db, market_df)

        total_assets = db.scalar(select(func.count()).select_from(Asset))
        total_prices = db.scalar(select(func.count()).select_from(DailyPrice))

    print(f"Upserted {asset_count} assets | Total rows in `assets`: {total_assets}")
    print(f"Upserted {price_count} price bars | Total rows in `daily_prices`: {total_prices}")


if __name__ == "__main__":
    run_ingestion()