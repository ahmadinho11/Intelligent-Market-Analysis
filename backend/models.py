from datetime import date, datetime, timezone
from sqlalchemy import (
    BigInteger,
    Boolean,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship
from backend.database import Base


class Asset(Base):
    __tablename__ = "assets"

    ticker: Mapped[str] = mapped_column(String(20), primary_key=True)
    yf_symbol: Mapped[str] = mapped_column(String(25), unique=True, nullable=False)
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    sector: Mapped[str] = mapped_column(String(60), nullable=False)
    market: Mapped[str] = mapped_column(String(30), nullable=False, default="PSX")
    is_shariah: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    prices: Mapped[list["DailyPrice"]] = relationship(
        back_populates="asset", cascade="all, delete-orphan"
    )
    risk_metrics: Mapped[list["RiskMetric"]] = relationship(
        back_populates="asset", cascade="all, delete-orphan"
    )


class DailyPrice(Base):
    __tablename__ = "daily_prices"
    __table_args__ = (
        UniqueConstraint("ticker", "price_date", name="uq_daily_prices_ticker_date"),
        Index("ix_daily_prices_ticker_date", "ticker", "price_date"),
    )

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    ticker: Mapped[str] = mapped_column(
        String(20), ForeignKey("assets.ticker", ondelete="CASCADE"), nullable=False
    )
    price_date: Mapped[date] = mapped_column(Date, nullable=False)
    open: Mapped[float] = mapped_column(Float, nullable=False)
    high: Mapped[float] = mapped_column(Float, nullable=False)
    low: Mapped[float] = mapped_column(Float, nullable=False)
    close: Mapped[float] = mapped_column(Float, nullable=False)
    volume: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)

    asset: Mapped["Asset"] = relationship(back_populates="prices")


class RiskMetric(Base):
    __tablename__ = "risk_metrics"
    __table_args__ = (
        UniqueConstraint("ticker", "as_of_date", name="uq_risk_metrics_ticker_date"),
        Index("ix_risk_metrics_ticker_date", "ticker", "as_of_date"),
    )

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    ticker: Mapped[str] = mapped_column(
        String(20), ForeignKey("assets.ticker", ondelete="CASCADE"), nullable=False
    )
    as_of_date: Mapped[date] = mapped_column(Date, nullable=False)
    observations: Mapped[int] = mapped_column(Integer, nullable=False)
    annual_return: Mapped[float] = mapped_column(Float, nullable=False)
    annual_volatility: Mapped[float] = mapped_column(Float, nullable=False)
    sharpe_ratio: Mapped[float] = mapped_column(Float, nullable=False)
    sortino_ratio: Mapped[float] = mapped_column(Float, nullable=False)
    hist_var_95: Mapped[float] = mapped_column(Float, nullable=False)
    hist_var_99: Mapped[float] = mapped_column(Float, nullable=False)
    param_var_95: Mapped[float] = mapped_column(Float, nullable=False)
    param_var_99: Mapped[float] = mapped_column(Float, nullable=False)
    cvar_95: Mapped[float] = mapped_column(Float, nullable=False)
    cvar_99: Mapped[float] = mapped_column(Float, nullable=False)
    max_drawdown: Mapped[float] = mapped_column(Float, nullable=False)
    max_dd_duration_days: Mapped[int] = mapped_column(Integer, nullable=False)
    market_beta: Mapped[float | None] = mapped_column(Float, nullable=True)
    computed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    asset: Mapped["Asset"] = relationship(back_populates="risk_metrics")
