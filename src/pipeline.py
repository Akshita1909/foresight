"""
src/pipeline.py  —  Project FORESIGHT  —  D1: Data Pipeline
============================================================
Ingests all four raw extracts, cleans them, and joins them into one
analysis-ready dataset.  Every cleaning decision is documented here.

Run:
    python src/pipeline.py

Outputs:
    data/processed/analysis_ready.parquet
    data/processed/data_quality_report.csv   (machine-readable issue log)
"""

import os
import re
import pandas as pd
import numpy as np

RAW   = "data/raw"
PROC  = "data/processed"
os.makedirs(PROC, exist_ok=True)

issues = []   # running log of data quality findings

def log(table, column, issue, action, n):
    issues.append({"table": table, "column": column, "issue": issue,
                   "action": action, "rows_affected": n})
    print(f"  [{table}] {column}: {issue} ({n} rows) → {action}")


# ── 1. SKU MASTER ─────────────────────────────────────────────────────────────

def clean_sku_master() -> pd.DataFrame:
    print("\n── SKU Master ──")
    df = pd.read_csv(f"{RAW}/sku_master.csv", parse_dates=["launch_date"])

    # Duplicates
    n = df.duplicated(subset="sku_id").sum()
    df = df.drop_duplicates(subset="sku_id", keep="first")
    log("sku_master", "sku_id", "duplicate rows", "keep first occurrence", n)

    # Normalise category labels (inconsistent case)
    bad = df["category"].str[0].str.islower()
    n = bad.sum()
    df["category"] = df["category"].str.title()
    log("sku_master", "category", "mixed-case labels", "title-case normalised", n)

    # Missing subcategory → fill with "Unknown"
    n = df["subcategory"].isna().sum()
    df["subcategory"] = df["subcategory"].fillna("Unknown")
    log("sku_master", "subcategory", "missing values", "filled 'Unknown'", n)

    # Missing list_price → impute from unit_cost × median margin per category
    n = df["list_price"].isna().sum()
    if n:
        med_margin = (df["list_price"] / df["unit_cost"]).median()
        df["list_price"] = df["list_price"].fillna(df["unit_cost"] * med_margin)
        log("sku_master", "list_price", "missing values",
            f"imputed unit_cost × {med_margin:.2f} (median category margin)", n)

    df["margin_pct"] = ((df["list_price"] - df["unit_cost"]) / df["list_price"]).round(4)

    return df


# ── 2. CALENDAR ───────────────────────────────────────────────────────────────

def clean_calendar() -> pd.DataFrame:
    print("\n── Calendar ──")
    df = pd.read_csv(f"{RAW}/calendar.csv", parse_dates=["date"])

    # Bad promo_event labels
    n = (df["promo_event"] == "UNKNOWN").sum()
    df.loc[df["promo_event"] == "UNKNOWN", "promo_event"] = None
    log("calendar", "promo_event", "UNKNOWN label (feed dropout)", "set to null", n)

    # Derived promo flag
    df["is_promo_period"] = df["promo_event"].notna().astype(int)

    return df


# ── 3. SALES DAILY ────────────────────────────────────────────────────────────

def clean_sales_daily(sku_master: pd.DataFrame) -> pd.DataFrame:
    print("\n── Sales Daily ──")
    df = pd.read_csv(f"{RAW}/sales_daily.csv", parse_dates=["date"])
    valid_skus = set(sku_master["sku_id"])

    # Duplicate rows (exact)
    n = df.duplicated().sum()
    df = df.drop_duplicates()
    log("sales_daily", "all", "exact duplicate rows", "dropped", n)

    # Missing units_sold → 0 (likely zero-sales day, not missing event)
    n = df["units_sold"].isna().sum()
    df["units_sold"] = df["units_sold"].fillna(0).astype(int)
    log("sales_daily", "units_sold", "missing values", "filled 0", n)

    # Negative revenue (data entry error)
    n = (df["revenue"] < 0).sum()
    df.loc[df["revenue"] < 0, "revenue"] = np.nan
    df["revenue"] = df["revenue"].fillna(df["units_sold"] * df["unit_price"])
    log("sales_daily", "revenue", "negative values", "recalculated from units × price", n)

    # Drop rows whose SKU doesn't exist in master (orphan records)
    n = (~df["sku_id"].isin(valid_skus)).sum()
    df = df[df["sku_id"].isin(valid_skus)]
    log("sales_daily", "sku_id", "SKU not in master", "dropped orphan rows", n)

    # Ensure date >= launch_date (sales before product launched)
    launch_map = sku_master.set_index("sku_id")["launch_date"]
    df["launch_date"] = df["sku_id"].map(launch_map)
    pre_launch = df["date"] < df["launch_date"]
    n = pre_launch.sum()
    df = df[~pre_launch].drop(columns="launch_date")
    log("sales_daily", "date", "sales before SKU launch_date", "dropped", n)

    # Weekly aggregation (needed later; keep daily for EDA)
    df["date"] = pd.to_datetime(df["date"])

    return df


# ── 4. INVENTORY SNAPSHOTS ────────────────────────────────────────────────────

def clean_inventory(sku_master: pd.DataFrame) -> pd.DataFrame:
    print("\n── Inventory Snapshots ──")
    df = pd.read_csv(f"{RAW}/inventory_snapshots.csv", parse_dates=["date"])

    # lead_time_days stored as "N days" string in some rows
    def parse_lead_time(v):
        if pd.isna(v):
            return np.nan
        v = str(v)
        nums = re.findall(r'\d+', v)
        return int(nums[0]) if nums else np.nan

    mixed = df["lead_time_days"].apply(lambda x: isinstance(x, str) and "days" in str(x))
    n = mixed.sum()
    df["lead_time_days"] = df["lead_time_days"].apply(parse_lead_time).astype("Int64")
    log("inventory_snapshots", "lead_time_days", "string 'N days' format",
        "parsed to integer", n)

    # Missing / negative on_hand_units → 0
    n_missing = df["on_hand_units"].isna().sum()
    n_neg     = (df["on_hand_units"].dropna() < 0).sum()
    df["on_hand_units"] = df["on_hand_units"].clip(lower=0).fillna(0).astype(int)
    log("inventory_snapshots", "on_hand_units", "missing values", "filled 0", n_missing)
    log("inventory_snapshots", "on_hand_units", "negative values", "clipped to 0", n_neg)

    df["total_available"] = df["on_hand_units"] + df["on_order_units"].fillna(0)

    return df


# ── 5. WEEKLY AGGREGATION ─────────────────────────────────────────────────────

def aggregate_weekly(sales: pd.DataFrame, calendar: pd.DataFrame) -> pd.DataFrame:
    """Aggregate daily sales to weekly SKU level (the forecasting grain)."""
    s = sales.copy()
    s["week_start"] = s["date"] - pd.to_timedelta(s["date"].dt.weekday, unit="D")

    cal = calendar[["date", "week", "season", "is_holiday",
                     "is_promo_period", "promo_event"]].copy()
    # Take the max promo flag and first event name per week
    cal["week_start"] = cal["date"] - pd.to_timedelta(
        pd.to_datetime(cal["date"]).dt.weekday, unit="D")
    cal_weekly = cal.groupby("week_start").agg(
        season        = ("season",        "first"),
        is_holiday    = ("is_holiday",    "max"),
        is_promo_week = ("is_promo_period","max"),
        promo_event   = ("promo_event",   "first"),
    ).reset_index()

    weekly = (
        s.groupby(["sku_id", "week_start"])
         .agg(units_sold = ("units_sold", "sum"),
              revenue    = ("revenue",    "sum"),
              avg_price  = ("unit_price", "mean"),
              promo_days = ("promo_flag", "sum"))
         .reset_index()
    )
    weekly = weekly.merge(cal_weekly, on="week_start", how="left")
    weekly["year"] = pd.to_datetime(weekly["week_start"]).dt.isocalendar().year
    weekly["week"] = pd.to_datetime(weekly["week_start"]).dt.isocalendar().week

    return weekly.sort_values(["sku_id", "week_start"]).reset_index(drop=True)


# ── MAIN ─────────────────────────────────────────────────────────────────────

def run_pipeline():
    print("=" * 60)
    print("Project FORESIGHT — Data Pipeline (D1)")
    print("=" * 60)

    sku_master = clean_sku_master()
    calendar   = clean_calendar()
    sales      = clean_sales_daily(sku_master)
    inventory  = clean_inventory(sku_master)
    weekly     = aggregate_weekly(sales, calendar)

    # ── Save outputs ──
    sku_master.to_parquet(f"{PROC}/sku_master_clean.parquet",  index=False)
    calendar.to_parquet(  f"{PROC}/calendar_clean.parquet",    index=False)
    sales.to_parquet(     f"{PROC}/sales_daily_clean.parquet", index=False)
    inventory.to_parquet( f"{PROC}/inventory_clean.parquet",   index=False)
    weekly.to_parquet(    f"{PROC}/weekly_sales.parquet",      index=False)

    # Data quality report
    dq = pd.DataFrame(issues)
    dq.to_csv(f"{PROC}/data_quality_report.csv", index=False)

    print("\n── Summary ──")
    print(f"  SKUs:                {sku_master['sku_id'].nunique():>6,}")
    print(f"  Calendar days:       {len(calendar):>6,}")
    print(f"  Sales rows (clean):  {len(sales):>6,}")
    print(f"  Inventory snapshots: {len(inventory):>6,}")
    print(f"  Weekly SKU-weeks:    {len(weekly):>6,}")
    print(f"  DQ issues logged:    {len(dq):>6}")
    print(f"\n  Outputs → {PROC}/")
    print("  Pipeline complete.")

    return sku_master, calendar, sales, inventory, weekly


if __name__ == "__main__":
    run_pipeline()
