from pathlib import Path
import numpy as np
import pandas as pd

DATA_DIR = Path(".")
orders = pd.read_csv(DATA_DIR / "orders_clean.csv")
orders["created_ist"] = pd.to_datetime(orders["created_ist"], format="ISO8601")

valid = orders[~orders["is_test"].fillna(False)].copy()
delivered = valid[valid["status"] == "DELIVERED"].copy()

# 1. Daytime Halo Effect: do night-active customers order more during the day?
cust_night_orders = (
    delivered[delivered["is_night"]]
    .groupby("customer_id")["order_id"]
    .nunique()
)
cust_day_orders = (
    delivered[~delivered["is_night"]]
    .groupby("customer_id")["order_id"]
    .nunique()
)

all_custs = pd.DataFrame(
    index=sorted(set(cust_night_orders.index).union(set(cust_day_orders.index)))
)
all_custs["night_orders"] = all_custs.index.map(cust_night_orders).fillna(0)
all_custs["day_orders"] = all_custs.index.map(cust_day_orders).fillna(0)
all_custs["is_night_user"] = all_custs["night_orders"] > 0

halo = all_custs.groupby("is_night_user")["day_orders"].agg(
    customers="count",
    mean_day_orders="mean",
    median_day_orders="median",
    total_day_orders="sum",
)

print("=== BONUS 1: DAYTIME HALO EFFECT (DELIVERED ORDERS PER CUSTOMER) ===")
print(halo)
if False in halo.index and True in halo.index:
  day_only_mean = halo.loc[False, "mean_day_orders"]
  night_user_mean = halo.loc[True, "mean_day_orders"]
  diff_pct = (
      ((night_user_mean - day_only_mean) / day_only_mean * 100)
      if day_only_mean > 0
      else np.nan
  )
  print(
      f"Day-only avg day orders: {day_only_mean:.3f} | Night-user avg day"
      f" orders: {night_user_mean:.3f} | Diff: {diff_pct:+.2f}%"
  )

# 2. 4-Week Night Demand Forecast (linear trend + last-4-week moving average)
night_wk = (
    delivered[delivered["is_night"]]
    .groupby("week_num")["order_id"]
    .nunique()
    .sort_index()
)

print("\n=== BONUS 2: WEEKLY NIGHT DELIVERED ORDERS & 4-WEEK FORECAST ===")
print(night_wk)

if len(night_wk) >= 4:
  x = np.arange(1, len(night_wk) + 1, dtype=float)
  y = night_wk.values.astype(float)
  slope, intercept = np.polyfit(x, y, 1)
  ma4 = float(np.mean(y[-4:]))

  last_wk = int(night_wk.index.max())
  print(
      "\nLinear trend formula: orders ="
      f" {slope:.2f} * week + {intercept:.2f}"
  )
  print(f"Last 4-week moving average: {ma4:.1f} orders/week\n")
  for step in range(1, 5):
    wk_future = last_wk + step
    lin_pred = slope * (len(night_wk) + step) + intercept
    print(
        f"Week {wk_future}: Linear trend = {lin_pred:.1f} | 4-wk MA ="
        f" {ma4:.1f}"
    )
# 3. Halo check, before vs after launch (weeks 1-8 vs 9-16): day orders per week
d = delivered[~delivered["is_night"]].assign(post=lambda x: x["week_num"] >= 9)
d = d.groupby(["customer_id", "post"]).size().unstack(fill_value=0)
d = d.reindex(delivered["customer_id"].unique(), fill_value=0) / 8
is_night = d.index.isin(cust_night_orders.index)
change = d[True] - d[False]
a, b = change[is_night], change[~is_night]
diff = a.mean() - b.mean()
se = np.sqrt(a.var() / len(a) + b.var() / len(b))

print("\n=== BONUS 1b: HALO, BEFORE VS AFTER LAUNCH (DAY ORDERS PER WEEK) ===")
print(d.groupby(is_night).mean())
print(f"Difference in change: {diff:+.4f} | 95% CI [{diff - 1.96 * se:+.4f}, {diff + 1.96 * se:+.4f}]")
