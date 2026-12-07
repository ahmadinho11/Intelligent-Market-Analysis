# Intelligent Financial Market Analytics Platform (PSX & FX)

An end-to-end quantitative market analytics, time-series forecasting, and portfolio optimization platform engineered for the **Pakistan Stock Exchange (PSX)** and **USD/PKR** macroeconomic tracking, featuring native **KMI-30 Shariah compliance** screening.

## 9-Asset Core Universe
- **Shariah-Compliant (KMI-30):** `MEBL` (Meezan Bank), `SYS` (Systems Ltd), `LUCK` (Lucky Cement), `OGDC` (Oil & Gas Development Co), `PSO` (Pakistan State Oil), `EFERT` (Engro Fertilizers)
- **Conventional Equities:** `BAFL` (Bank Alfalah), `ABL` (Allied Bank)
- **Macro FX Benchmark:** `PKR=X` (USD/PKR Exchange Rate)

## Architecture & Tech Stack
- **Data Engineering:** Python 3.12+, Pandas, NumPy, `yfinance` (`.KA` endpoints with corporate split/bonus smoothing)
- **Database Layer:** PostgreSQL 18.7, SQLAlchemy 2.0 ORM, idempotent `ON CONFLICT DO UPDATE` batch upserts
- **Quantitative & ML Engine *(Week 2–4)*:** Technical indicators (SMA/EMA, RSI, MACD, Bollinger Bands), VaR/CVaR risk modeling, ARIMA, XGBoost, LSTM, Markowitz Mean-Variance Optimization
- **API & Presentation *(Week 5)*:** FastAPI REST services + Dark-Mode Streamlit & Plotly dashboard
- **DevOps & Automation *(Week 6)*:** Pytest, Docker Compose, GitHub Actions / n8n EOD orchestration

## Quickstart
1. **Create & activate virtual environment:**
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   pip install -r requirements.txt
