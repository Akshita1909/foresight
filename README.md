# Project FORESIGHT — Demand & Inventory Intelligence
**Client:** NorthBay Living (simulated) · **Program:** Zidio Internship · **Role:** Data Scientist

---

## Problem
NorthBay Living stocks out of best-sellers and overstocks slow movers, planning on gut feel and spreadsheets. FORESIGHT turns their own data into a weekly demand forecast, a stockout/overstock risk score, and a planning dashboard the ops team can use without a data scientist in the room.

---

## Live Links
| | URL |
|---|---|
| 📊 Planning Dashboard | https://foresight-g3qetvadra2gtk2zv2trxn.streamlit.app |
| ⚡ Scoring API | https://foresight-api-e03q.onrender.com |
| 📖 API Docs | https://foresight-api-e03q.onrender.com/docs |

---

## Deliverables
| # | Deliverable | Status |
|---|---|---|
| D1 | Reproducible data pipeline | ✅ |
| D2 | EDA & data-quality memo | ✅ |
| D3 | Demand forecast model (beats seasonal-naive) | ✅ |
| D4 | Risk scoring (stockout / overstock) | ✅ |
| D5 | Streamlit planning dashboard | ✅ |
| D6 | Deployed FastAPI scoring service | ✅ |
| D7 | Executive readout (rupee impact) | ✅ |

---

## Backtest Results (WAPE vs Baseline)

| Model | WAPE | vs Seasonal-Naive |
|---|---|---|
| Seasonal-naive baseline | 37.6% | — |
| **LightGBM (final model)** | **31.0%** | **+17.4% improvement** |

- Validation: Rolling-origin cross-validation, 5 folds
- Bias: −0.08 units/week (essentially unbiased)
- No data leakage — all lag features computed on past data only
- Fold results: +21.7%, +24.5%, +12.6%, +26.3%, −5.7%

---

## Business Impact

| Metric | Value |
|---|---|
| Revenue at risk (stockouts) | ₹142,171,477 |
| Capital locked (overstock) | ₹158,052,869 |
| **Total impact** | **₹300,224,346** |
| SKUs needing reorder | 9 |
| SKUs to markdown/clear | 126 |

---

## Setup & Run

```bash
git clone https://github.com/Akshita1909/foresight.git
cd foresight
pip install -r requirements.txt

# 1. Generate synthetic data
python generate_data.py

# 2. Run the cleaning pipeline
python src/pipeline.py

# 3. Run EDA + baseline (Colab or local)
python notebooks/01_eda_baseline.py

# 4. Train & backtest model (Colab or local)
python notebooks/02_model_risk.py

# 5. Run dashboard locally
streamlit run app/dashboard.py

# 6. Run scoring service locally
uvicorn service.main:app --reload
```

---

## Repository Structure

```
foresight/
├── data/
│   ├── raw/                        # Generated extracts
│   └── processed/                  # Clean parquet files + DQ report
├── notebooks/
│   ├── 01_eda_baseline.py          # D2: EDA, insights, seasonal-naive baseline
│   └── 02_model_risk.py            # D3+D4: LightGBM model + risk scoring
├── src/
│   └── pipeline.py                 # D1: ingest + clean + feature engineering
├── app/
│   └── dashboard.py                # D5: Streamlit planning dashboard
├── service/
│   └── main.py                     # D6: FastAPI scoring endpoint
├── reports/
│   └── FORESIGHT_Executive_Readout.pptx   # D7: stakeholder deck
├── generate_data.py                # Synthetic data generator
├── requirements.txt
└── README.md
```

---

## Key Assumptions
- Synthetic data modelled on a real D2C brand's structure; intentional quality issues seeded.
- Stockout risk threshold: projected stock < 1.5× average weekly demand over lead time.
- Overstock threshold: on-hand > 8× average weekly demand.
- Rupee impact: stockout = forecast demand × list price; overstock = on-hand × unit cost.
- SKUs with < 4 weeks of history excluded from model training (insufficient lag features).

---

## Data Quality Issues Found & Fixed
See `data/processed/data_quality_report.csv` for full log.

| Table | Issue | Rows | Fix |
|---|---|---|---|
| sku_master | Duplicate rows | 5 | Kept first occurrence |
| sku_master | Mixed-case category labels | 10 | Title-cased |
| sku_master | Missing subcategory | 6 | Filled 'Unknown' |
| sku_master | Missing list_price | 3 | Imputed via median margin |
| sales_daily | Exact duplicate rows | 200 | Dropped |
| sales_daily | Missing units_sold | 1,151 | Filled 0 |
| sales_daily | Negative revenue | 576 | Recalculated from units × price |
| inventory_snapshots | lead_time as "N days" string | 708 | Parsed to integer |
| inventory_snapshots | Missing/negative on_hand | 477 | Clipped to 0 |
| calendar | UNKNOWN promo labels | 2 | Set to null |

All fixes are coded in `src/pipeline.py` — no manual spreadsheet steps.

---

## Methodology Note
An initial model version had target leakage through SKU-level aggregate features computed on the full dataset before CV splits. This was caught during validation and fixed by computing those statistics from training data only within each fold, and by relaxing the feature-completeness requirement so early CV folds retain sufficient training rows. The reported WAPE of 31.0% is the corrected, leakage-free result.
