from pathlib import Path
import pandas as pd

DATA_DIR = Path(".")
orders = pd.read_csv(DATA_DIR / "orders.csv")

raw_count = len(orders)
utc_raw_count = orders["created_at"].astype(str).str.endswith("Z").sum()
exact_dup_count = orders.duplicated(keep="first").sum()

# 1. Standardize city names (case-insensitive mapping to the 4 core cities)
city_map = {
    "bengaluru": "Bengaluru",
    "bangalore": "Bengaluru",
    "blr": "Bengaluru",
    "mumbai": "Mumbai",
    "bombay": "Mumbai",
    "gurugram": "Gurugram",
    "gurgaon": "Gurugram",
    "hyderabad": "Hyderabad",
    "hyd": "Hyderabad",
}
orders["city_clean"] = (
    orders["city"].astype(str).str.strip().str.lower().map(city_map)
)

# 2. Parse timestamps cleanly:
# Rows with 'Z' are UTC -> convert to UTC, then convert to Asia/Kolkata (IST)
# Rows without 'Z' are IST -> localize to Asia/Kolkata (IST)
s = orders["created_at"].astype(str).str.strip()
is_utc = s.str.endswith("Z")

dt_utc = pd.to_datetime(s[is_utc], utc=True, format="ISO8601")
dt_ist_from_utc = dt_utc.dt.tz_convert("Asia/Kolkata")

dt_ist_naive = pd.to_datetime(s[~is_utc], format="ISO8601")
dt_ist_from_ist = dt_ist_naive.dt.tz_localize("Asia/Kolkata")

created_ist = pd.Series(index=orders.index, dtype="datetime64[ns, Asia/Kolkata]")
created_ist.loc[is_utc] = dt_ist_from_utc
created_ist.loc[~is_utc] = dt_ist_from_ist

orders["created_ist"] = created_ist
orders["order_date_ist"] = orders["created_ist"].dt.date
orders["order_hour_ist"] = orders["created_ist"].dt.hour
# Night window: 00:00 to 04:00 IST -> hours 0, 1, 2, 3
orders["is_night"] = orders["order_hour_ist"].between(0, 3)

# 16-week window starting 2026-08-03 00:00:00 IST
launch_start = pd.Timestamp("2026-08-03 00:00:00", tz="Asia/Kolkata")
orders["week_num"] = (
    ((orders["created_ist"] - launch_start).dt.total_seconds() // (7 * 86400))
    .astype(int)
    + 1
)

# 3. Deduplicate on order_id (keep first occurrence)
before_dedup_id = len(orders)
orders_dedup = orders.drop_duplicates(subset=["order_id"], keep="first").copy()
removed_dup_order_ids = before_dedup_id - len(orders_dedup)

# Save cleaned orders file (leaving raw orders.csv untouched)
out_path = DATA_DIR / "orders_clean.csv"
orders_dedup.to_csv(out_path, index=False)

print("=== CLEANING SUMMARY ===")
print("Raw rows:", raw_count)
print("Raw rows with UTC ('Z') timestamps:", utc_raw_count)
print("Exact full-row duplicates (keep='first'):", exact_dup_count)
print("Duplicate order_id rows removed (keep='first'):", removed_dup_order_ids)
print("Rows saved to orders_clean.csv:", len(orders_dedup))
print("\nUnmapped city values (should be 0):")
print(orders_dedup["city_clean"].isna().sum())
print("\nCity counts after cleaning:")
print(orders_dedup["city_clean"].value_counts(dropna=False))
print("\nNight vs Day (all deduplicated rows, including test/refund/cancel):")
print(orders_dedup["is_night"].value_counts())