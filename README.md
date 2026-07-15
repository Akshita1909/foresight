# Project FORESIGHT — Demand & Inventory Intelligence
**Client:** NorthBay Living (simulated) · **Program:** Zidio Internship · **Role:** Data Scientist

---

## Problem
NorthBay Living stocks out of best-sellers and overstocks slow movers, planning on gut feel and
spreadsheets. FORESIGHT turns their own data into a weekly demand forecast, a stockout/overstock
risk score, and a planning dashboard the ops team can use without a data scientist in the room.

## Deliverables
| # | Deliverable | Status |
|---|---|---|
| D1 | Reproducible data pipeline | ✅ |
| D2 | EDA & data-quality memo | 🔄 |
| D3 | Demand forecast model (beats seasonal-naive) | 🔄 |
| D4 | Risk scoring (stockout / overstock) | 🔄 |
| D5 | Streamlit planning dashboard | 🔄 |
| D6 | Deployed FastAPI scoring service | 🔄 |
| D7 | Executive readout (rupee impact) | 🔄 |

## Backtest Results (WAPE vs Baseline)
> _Updated after Week 3 modelling._

| Model | WAPE | vs Seasonal-Naive |
|---|---|---|
| Seasonal-naive (baseline) | — | — |
| Final model | — | — |

## Setup & Run

```bash
git clone <repo-url>
cd foresight
pip install -r requirements.txt

# 1. Generate synthetic data
python generate_data.py

# 2. Run the cleaning pipeline
python src/pipeline.py

# 3. EDA notebook
jupyter notebook notebooks/01_eda.ipynb

# 4. Train & backtest model
python src/forecast.py

# 5. Run dashboard locally
streamlit run app/dashboard.py

# 6. Run scoring service locally
uvicorn service.main:app --reload
```

## Repository Structure
```
foresight/
├── data/
│   ├── raw/                  # Generated extracts (gitignored if large)
│   └── processed/            # Clean parquet files + DQ report
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_baseline.ipynb
│   └── 03_model.ipynb
├── src/
│   ├── pipeline.py           # D1: ingest + clean + feature engineering
│   ├── forecast.py           # D3: model train / predict / backtest
│   └── risk.py               # D4: stockout / overstock scoring
├── app/
│   └── dashboard.py          # D5: Streamlit planning dashboard
├── service/
│   └── main.py               # D6: FastAPI scoring endpoint
├── reports/
│   ├── eda_memo.md           # D2: data-quality & EDA insight memo
│   └── executive_readout.pdf # D7: stakeholder deck
├── generate_data.py          # Synthetic data generator
├── requirements.txt
└── README.md
```

## Key Assumptions
- Synthetic data modelled on a real D2C brand's structure; intentional quality issues seeded.
- Stockout risk threshold: projected stock < 1.5× average weekly demand over lead time.
- Overstock threshold: on-hand > 8× average weekly demand.
- Rupee impact: stockout = forecast demand × list price; overstock = on-hand × unit cost.

## Data Quality Issues Found
See `data/processed/data_quality_report.csv` for the full log. Summary:
- **sku_master**: 5 duplicate rows, 10 mixed-case category labels, 6 missing subcategories, 3 missing list prices.
- **sales_daily**: 200 exact duplicate rows, 1,151 missing units_sold, 576 negative revenue values.
- **inventory_snapshots**: 708 lead_time_days in string format, 472 missing + 5 negative on_hand_units.
- **calendar**: 2 `UNKNOWN` promo_event labels.
