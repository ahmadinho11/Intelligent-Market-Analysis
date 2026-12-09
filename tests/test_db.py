from datetime import date
import pandas as pd
import pytest
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError

from backend.database import SessionLocal, engine
from backend.models import Asset, DailyPrice
from data_pipeline.cleaner import adjust_unadjusted_splits, standardize_yf_df
from data_pipeline.ingest import upsert_daily_prices


@pytest.fixture
def db_session():
    """Provides an isolated PostgreSQL session that rolls back after each test."""
    connection = engine.connect()
    transaction = connection.begin()
    session = SessionLocal(bind=connection)
    try:
        yield session
    finally:
        session.close()
        if transaction.is_active:
            transaction.rollback()
        connection.close()



# --- 1. Data Cleaner Unit Tests ---

def test_adjust_unadjusted_splits_smooths_5_for_1_drop():
    raw_df = pd.DataFrame(
        {
            "ticker": ["LUCK", "LUCK", "LUCK"],
            "date": pd.to_datetime(["2025-02-27", "2025-02-28", "2025-03-03"]),
            "open": [1000.0, 1010.0, 202.0],
            "high": [1020.0, 1025.0, 205.0],
            "low": [990.0, 1000.0, 198.0],
            "close": [1000.0, 1000.0, 200.0],
            "volume": [100000, 120000, 600000],
        }
    )
    cleaned = adjust_unadjusted_splits(raw_df)
    assert cleaned["close"].iloc[0] == pytest.approx(200.0)
    assert cleaned["close"].iloc[1] == pytest.approx(200.0)
    assert cleaned["volume"].iloc[0] == 500000


def test_standardize_yf_df_handles_empty_input():
    empty_clean = standardize_yf_df(pd.DataFrame(), "MEBL")
    assert list(empty_clean.columns) == [
        "ticker", "date", "open", "high", "low", "close", "volume"
    ]
    assert empty_clean.empty


# --- 2. PostgreSQL Schema & Data Integrity Tests ---

def test_assets_table_contains_9_universe_tickers(db_session):
    tickers = set(db_session.scalars(select(Asset.ticker)).all())
    expected = {"MEBL", "BAFL", "ABL", "SYS", "LUCK", "OGDC", "PSO", "EFERT", "PKR=X"}
    assert tickers == expected


def test_shariah_screening_returns_6_kmi30_equities(db_session):
    shariah_tickers = set(
        db_session.scalars(select(Asset.ticker).where(Asset.is_shariah.is_(True))).all()
    )
    assert shariah_tickers == {"MEBL", "SYS", "LUCK", "OGDC", "PSO", "EFERT"}

    fx_asset = db_session.get(Asset, "PKR=X")
    assert fx_asset is not None
    assert fx_asset.is_shariah is None


def test_daily_prices_populated_without_duplicates(db_session):
    total_rows = db_session.scalar(select(func.count()).select_from(DailyPrice))
    distinct_pairs = db_session.scalar(
        select(func.count(func.distinct(DailyPrice.ticker + "_" + DailyPrice.price_date.cast(Asset.ticker.type))))
    )
    assert total_rows >= 13500
    assert total_rows == distinct_pairs


def test_unique_constraint_blocks_duplicate_ticker_date(db_session):
    dup_bar = DailyPrice(
        ticker="MEBL",
        price_date=date(2025, 1, 2),
        open=200.0,
        high=205.0,
        low=198.0,
        close=202.0,
        volume=100000,
    )
    db_session.add(dup_bar)
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()


def test_upsert_daily_prices_is_idempotent_in_transaction(db_session):
    before_count = db_session.scalar(select(func.count()).select_from(DailyPrice))
    sample_df = pd.DataFrame(
        {
            "ticker": ["MEBL"],
            "date": ["2025-01-02"],
            "open": [210.0],
            "high": [215.0],
            "low": [208.0],
            "close": [212.0],
            "volume": [500000],
        }
    )
    upsert_daily_prices(db_session, sample_df)
    after_count = db_session.scalar(select(func.count()).select_from(DailyPrice))
    assert after_count == before_count