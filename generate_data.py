"""
generate_data.py
Generates synthetic NorthBay Living extracts for Project FORESIGHT.
Produces four CSV files in data/raw/:
  - sales_daily.csv
  - sku_master.csv
  - calendar.csv
  - inventory_snapshots.csv

Intentional data quality issues are seeded so the cleaning pipeline
has real work to do (missing values, duplicates, inconsistent labels,
type errors) — exactly what a real client extract would contain.

Run: python generate_data.py
"""

import numpy as np
import pandas as pd
import random
from datetime import date, timedelta

SEED = 42
np.random.seed(SEED)
random.seed(SEED)

# ── CONFIG ────────────────────────────────────────────────────────────────────
START_DATE = date(2022, 1, 1)
END_DATE   = date(2024, 3, 31)   # ~2.25 years of daily history
N_SKUS     = 200

CATEGORIES = {
    "Furnishings":    ["Sofas", "Beds", "Tables", "Chairs", "Storage"],
    "Decor":          ["Wall Art", "Lighting", "Rugs", "Cushions", "Mirrors"],
    "Small Appliances":["Kitchen", "Cleaning", "Personal Care", "Fans", "Heaters"],
    "Textiles":       ["Bedding", "Curtains", "Towels", "Throws"],
    "Outdoor":        ["Garden Furniture", "Planters", "Lighting"],
}

PROMO_EVENTS = [
    ("Diwali Sale",        date(2022, 10, 20), date(2022, 10, 27)),
    ("New Year Sale",      date(2023,  1,  1), date(2023,  1,  5)),
    ("Summer Clearance",   date(2023,  5, 15), date(2023,  5, 25)),
    ("Independence Day",   date(2023,  8, 10), date(2023,  8, 15)),
    ("Diwali Sale",        date(2023, 11,  5), date(2023, 11, 14)),
    ("Year-End Blowout",   date(2023, 12, 26), date(2023, 12, 31)),
    ("Valentine's Day",    date(2024,  2, 10), date(2024,  2, 14)),
    ("Holi Sale",          date(2024,  3, 20), date(2024,  3, 25)),
]

HOLIDAYS = [
    date(2022,  1, 26), date(2022,  8, 15), date(2022, 10, 24), date(2022, 11,  8),
    date(2023,  1, 26), date(2023,  8, 15), date(2023, 11, 13), date(2023, 12, 25),
    date(2024,  1, 26), date(2024,  3, 25),
]

# ── HELPERS ───────────────────────────────────────────────────────────────────

def date_range(start, end):
    return [start + timedelta(days=i) for i in range((end - start).days + 1)]

ALL_DATES = date_range(START_DATE, END_DATE)

def season(d):
    m = d.month
    if m in [3, 4, 5]:   return "Spring"
    if m in [6, 7, 8]:   return "Summer"
    if m in [9, 10, 11]: return "Autumn"
    return "Winter"

def week_of_year(d):
    return d.isocalendar()[1]

promo_event_map = {}
for name, s, e in PROMO_EVENTS:
    for d in date_range(s, e):
        if START_DATE <= d <= END_DATE:
            promo_event_map[d] = name

holiday_set = set(HOLIDAYS)

# ── 1. SKU MASTER ─────────────────────────────────────────────────────────────

def build_sku_master():
    rows = []
    sku_id = 1000
    for cat, subs in CATEGORIES.items():
        n = N_SKUS // len(CATEGORIES)
        for _ in range(n):
            sub = random.choice(subs)
            cost = round(np.random.uniform(200, 8000), 2)
            list_price = round(cost * np.random.uniform(1.4, 2.8), 2)
            # random launch date — some SKUs are newer (sparse history)
            launch = START_DATE + timedelta(days=random.randint(0, 500))
            rows.append({
                "sku_id":      f"SKU{sku_id}",
                "category":    cat,
                "subcategory": sub,
                "launch_date": launch,
                "unit_cost":   cost,
                "list_price":  list_price,
            })
            sku_id += 1

    df = pd.DataFrame(rows)

    # ── intentional data quality issues ──
    # 1. Inconsistent category labels (mixed case)
    bad_idx = df.sample(frac=0.05, random_state=1).index
    df.loc[bad_idx, "category"] = df.loc[bad_idx, "category"].str.lower()

    # 2. A few missing subcategories
    df.loc[df.sample(frac=0.03, random_state=2).index, "subcategory"] = np.nan

    # 3. A handful of duplicate rows
    dupes = df.sample(5, random_state=3)
    df = pd.concat([df, dupes], ignore_index=True)

    # 4. One missing list_price
    df.loc[df.sample(3, random_state=4).index, "list_price"] = np.nan

    return df

# ── 2. CALENDAR ───────────────────────────────────────────────────────────────

def build_calendar():
    rows = []
    for d in ALL_DATES:
        iso = d.isocalendar()
        rows.append({
            "date":        d,
            "week":        iso[1],
            "month":       d.month,
            "year":        d.year,
            "day_of_week": d.weekday(),      # 0=Mon
            "season":      season(d),
            "is_holiday":  int(d in holiday_set),
            "is_weekend":  int(d.weekday() >= 5),
            "promo_event": promo_event_map.get(d, None),
        })
    df = pd.DataFrame(rows)

    # ── intentional issue: a few date nulls (data feed dropout) ──
    df.loc[df.sample(2, random_state=5).index, "promo_event"] = "UNKNOWN"

    return df

# ── 3. SALES DAILY ────────────────────────────────────────────────────────────

def sku_demand_profile(sku_row):
    """Returns (base_demand, trend_weekly, seasonality_weights, volatility)."""
    cat = str(sku_row["category"]).lower()
    price = sku_row["list_price"] if pd.notna(sku_row["list_price"]) else 1000

    # base demand inversely related to price (high-ticket = fewer units)
    base = max(1, int(np.random.lognormal(mean=3.5 - np.log(price / 500 + 1), sigma=0.6)))

    # category seasonality weights (12 months)
    if "furnish" in cat or "outdoor" in cat:
        sw = [0.7,0.7,0.9,1.1,1.2,1.3,1.1,1.0,0.9,1.0,1.0,0.8]
    elif "textile" in cat:
        sw = [1.2,0.9,0.8,0.8,0.7,0.7,0.9,0.9,1.0,1.1,1.3,1.4]
    elif "applian" in cat:
        sw = [1.1,1.0,0.9,0.9,0.8,1.3,1.4,1.2,0.9,1.0,1.1,1.2]
    else:  # decor
        sw = [0.8,0.8,0.9,1.0,1.0,0.9,0.9,0.9,1.0,1.2,1.4,1.3]

    trend = np.random.uniform(-0.001, 0.003)    # slight weekly growth
    vol   = np.random.uniform(0.1, 0.5)
    return base, trend, sw, vol

def build_sales_daily(sku_master):
    skus = sku_master.drop_duplicates("sku_id").set_index("sku_id")
    rows = []

    for sku_id, sku_row in skus.iterrows():
        launch = pd.to_datetime(sku_row["launch_date"]).date()
        base, trend, sw, vol = sku_demand_profile(sku_row)
        lp = sku_row["list_price"] if pd.notna(sku_row["list_price"]) else 500

        week_num = 0
        for d in ALL_DATES:
            if d < launch:
                continue

            if d.weekday() == 0:
                week_num += 1

            # seasonal multiplier
            s_mult = sw[d.month - 1]
            # trend
            t_mult = 1 + trend * week_num
            # weekend lift
            w_mult = 1.3 if d.weekday() >= 5 else 1.0
            # holiday lift
            h_mult = 1.5 if d in holiday_set else 1.0
            # promo
            is_promo = int(d in promo_event_map)
            p_mult = np.random.uniform(1.8, 2.8) if is_promo else 1.0

            mu = base * s_mult * t_mult * w_mult * h_mult * p_mult
            units = max(0, int(np.random.negative_binomial(max(1, int(mu)), 0.6)))

            # price: list ± small daily variation, promo discount
            price_factor = np.random.uniform(0.95, 1.05)
            if is_promo:
                price_factor *= np.random.uniform(0.70, 0.90)
            unit_price = round(lp * price_factor, 2)
            revenue    = round(units * unit_price, 2)

            rows.append({
                "date":       d,
                "sku_id":     sku_id,
                "units_sold": units,
                "revenue":    revenue,
                "unit_price": unit_price,
                "promo_flag": is_promo,
            })

    df = pd.DataFrame(rows)

    # ── intentional data quality issues ──
    # 1. ~1% missing units_sold
    df.loc[df.sample(frac=0.01, random_state=6).index, "units_sold"] = np.nan
    # 2. ~0.5% negative revenue (data entry error)
    df.loc[df.sample(frac=0.005, random_state=7).index, "revenue"] = -99
    # 3. A few duplicate rows
    dupes = df.sample(200, random_state=8)
    df = pd.concat([df, dupes], ignore_index=True)
    # 4. Mixed date formats in a small slice
    # (we leave as date objects; pipeline must parse correctly)

    return df

# ── 4. INVENTORY SNAPSHOTS ────────────────────────────────────────────────────

def build_inventory_snapshots(sku_master, sales_daily):
    """Weekly snapshots (every Sunday) per SKU."""
    skus = sku_master.drop_duplicates("sku_id")["sku_id"].tolist()

    # weekly sales summary to inform on-hand simulation
    sd = sales_daily.copy()
    sd["units_sold"] = pd.to_numeric(sd["units_sold"], errors="coerce").fillna(0)
    sd["date"] = pd.to_datetime(sd["date"])
    sd["week_start"] = sd["date"] - pd.to_timedelta(sd["date"].dt.weekday, unit="D")
    weekly = sd.groupby(["sku_id", "week_start"])["units_sold"].sum().reset_index()
    weekly.columns = ["sku_id", "week_start", "weekly_sold"]

    snapshot_dates = [d for d in ALL_DATES if d.weekday() == 6]  # Sundays

    rows = []
    on_hand = {s: int(np.random.uniform(50, 500)) for s in skus}

    for snap_d in snapshot_dates:
        for sku_id in skus:
            # sold in the past week
            ws = snap_d - timedelta(days=6)
            mask = (weekly["sku_id"] == sku_id) & (weekly["week_start"] == pd.Timestamp(ws))
            sold = int(weekly.loc[mask, "weekly_sold"].sum())

            on_hand[sku_id] = max(0, on_hand[sku_id] - sold)

            # reorder trigger
            reorder_pt = int(np.random.uniform(20, 80))
            lead_time  = int(np.random.choice([7, 10, 14, 21]))
            on_order   = 0
            if on_hand[sku_id] <= reorder_pt:
                on_order = int(np.random.uniform(100, 400))
                on_hand[sku_id] += on_order   # simplified: arrives immediately next snap

            rows.append({
                "date":           snap_d,
                "sku_id":         sku_id,
                "on_hand_units":  on_hand[sku_id],
                "on_order_units": on_order,
                "lead_time_days": lead_time,
                "reorder_point":  reorder_pt,
            })

    df = pd.DataFrame(rows)

    # ── intentional issues ──
    # 1. Missing on_hand for ~2% rows
    df.loc[df.sample(frac=0.02, random_state=9).index, "on_hand_units"] = np.nan
    # 2. A few impossible negatives
    df.loc[df.sample(5, random_state=10).index, "on_hand_units"] = -1
    # 3. lead_time stored as string in a slice
    bad = df.sample(frac=0.03, random_state=11).index
    df["lead_time_days"] = df["lead_time_days"].astype(object)
    df.loc[bad, "lead_time_days"] = df.loc[bad, "lead_time_days"].astype(str) + " days"

    return df

# ── MAIN ─────────────────────────────────────────────────────────────────────

def main():
    import os
    out = "data/raw"
    os.makedirs(out, exist_ok=True)

    print("Building SKU master …")
    sku_master = build_sku_master()
    sku_master.to_csv(f"{out}/sku_master.csv", index=False)
    print(f"  sku_master.csv  — {len(sku_master):,} rows")

    print("Building calendar …")
    calendar = build_calendar()
    calendar.to_csv(f"{out}/calendar.csv", index=False)
    print(f"  calendar.csv    — {len(calendar):,} rows")

    print("Building sales_daily (this takes ~30 s) …")
    sales_daily = build_sales_daily(sku_master)
    sales_daily.to_csv(f"{out}/sales_daily.csv", index=False)
    print(f"  sales_daily.csv — {len(sales_daily):,} rows")

    print("Building inventory_snapshots …")
    inv = build_inventory_snapshots(sku_master, sales_daily)
    inv.to_csv(f"{out}/inventory_snapshots.csv", index=False)
    print(f"  inventory_snapshots.csv — {len(inv):,} rows")

    print("\nDone. Files in data/raw/")

if __name__ == "__main__":
    main()
