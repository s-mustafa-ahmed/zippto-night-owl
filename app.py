import json
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Zippto Night Owl Dashboard", layout="wide")

DATA_DIR = Path(".")


def fmt_inr_short(val: float) -> str:
  abs_val = abs(val)
  sign = "-" if val < 0 else ""
  if abs_val >= 1_00_00_000:
    return f"{sign}₹{abs_val / 1_00_00_000:.2f} Cr"
  if abs_val >= 1_00_000:
    return f"{sign}₹{abs_val / 1_00_000:.2f} L"
  if abs_val >= 1_000:
    return f"{sign}₹{abs_val / 1_000:.1f}K"
  return f"{sign}₹{abs_val:,.0f}"


def answer_data_question(
    q: str, delivered: pd.DataFrame, valid: pd.DataFrame
) -> str:
  ql = q.lower().strip()
  if not ql:
    return "Type a question like 'margin in gurugram', 'night repeat rate', 'ab lift', or 'forecast'."

  # City-specific check
  cities_found = [
      c for c in ["Bengaluru", "Mumbai", "Gurugram", "Hyderabad"] if c.lower() in ql
  ]
  if cities_found and ("margin" in ql or "gmv" in ql or "order" in ql):
    c = cities_found[0]
    sub = delivered[delivered["city_clean"] == c]
    night_sub = sub[sub["is_night"]]
    return (
        f"**{c}** (delivered): {len(sub):,} total orders, GMV"
        f" {fmt_inr_short(sub['gmv'].sum())} (exact ₹{sub['gmv'].sum():,.2f}),"
        f" overall avg margin ₹{sub['contribution_margin'].mean():.2f}/order,"
        f" night avg margin ₹{night_sub['contribution_margin'].mean():.2f}/order"
        f" across {len(night_sub):,} night orders."
    )

  if "repeat" in ql:
    night_deliv = delivered[delivered["is_night"]]
    counts = night_deliv.groupby("customer_id")["order_id"].nunique()
    rate = (counts >= 2).mean() * 100 if len(counts) else 0.0
    return (
        f"Among {len(counts):,} night customers with delivered orders,"
        f" {(counts >= 2).sum():,} placed 2+ night orders ({rate:.2f}% repeat"
        " rate)."
    )

  if "refund" in ql:
    since = delivered[delivered["order_date_ist"] >= pd.Timestamp("2026-09-28").date()]
    r = since.groupby("is_night")[["refund_gmv", "gmv"]].sum()
    rate = r["refund_gmv"] / r["gmv"] * 100
    return f"Refund rate since launch: night {rate[True]:.2f}% vs. day {rate[False]:.2f}% of GMV."

  if "halo" in ql or "daytime" in ql:
    h = halo_table(delivered)["Day orders per customer"]
    return (
        f"Daytime orders per customer: night users average {h['Night users']:.2f} vs. day-only users"
        f" {h['Day-only users']:.2f}. No positive halo is visible, though this is not a causal test."
    )

  if "forecast" in ql or "week 17" in ql or "next 4" in ql:
    _, fc = night_forecast(delivered)
    trend = ", ".join(f"week {w}: {v:,}" for w, v in zip(fc["Week"], fc["Linear trend"]))
    return f"Night order forecast (linear trend): {trend}. Four-week average: {fc['4-week average'][0]:,}."

  if "experiment" in ql or "a/b" in ql or "free_delivery" in ql or "lift" in ql:
    t = ab_stats(delivered)
    c, f = t["control"], t["free_delivery"]
    return (
        f"Since launch, free_delivery placed {f['per_user']:.4f} delivered night orders per assigned user vs."
        f" {c['per_user']:.4f} in control ({(f['per_user'] / c['per_user'] - 1) * 100:+.2f}%). Night margin before"
        f" store cost per user was ₹{f['margin_user']:.2f} vs. ₹{c['margin_user']:.2f}."
    )

  return (
      "I can answer questions about **city margin/GMV** (e.g., *margin in"
      " Gurugram*), **night repeat rate**, **night refund rate**, **daytime"
      " halo**, **4-week forecast**, or **A/B experiment lift**."
  )


def ab_stats(delivered):
  exp = pd.read_csv(DATA_DIR / "experiment_assignment.csv")
  since = delivered[delivered["is_night"] & (delivered["order_date_ist"] >= pd.Timestamp("2026-09-28").date())]
  since = since.drop(columns=["experiment_group"]).merge(exp[["customer_id", "experiment_group"]], on="customer_id")
  out = {}
  for g, users in exp["experiment_group"].value_counts().items():
    x = since[since["experiment_group"] == g]
    out[g] = dict(users=users, conv=x["customer_id"].nunique() / users * 100, per_user=len(x) / users,
                  aov=x["gmv"].mean(), fee=x["delivery_fee"].mean(), margin_order=x["margin_before_store"].mean(),
                  margin_user=x["margin_before_store"].sum() / users)
  return out


def halo_table(delivered):
  day = delivered[~delivered["is_night"]].groupby("customer_id").size()
  users = pd.Index(delivered["customer_id"].unique())
  night = users.isin(delivered.loc[delivered["is_night"], "customer_id"])
  h = pd.DataFrame({"Group": np.where(night, "Night users", "Day-only users"),
                    "day": day.reindex(users).fillna(0).values})
  return h.groupby("Group")["day"].agg(Customers="count", Average="mean").rename(
      columns={"Average": "Day orders per customer"}).round(2)


def night_forecast(delivered):
  wk = delivered[delivered["is_night"] & delivered["week_num"].between(9, 16)].groupby("week_num").size()
  slope, icpt = np.polyfit(wk.index, wk.values, 1)
  future = [17, 18, 19, 20]
  fc = pd.DataFrame({"Week": future, "Linear trend": [round(slope * w + icpt) for w in future],
                     "4-week average": round(wk.tail(4).mean())})
  return wk, fc


@st.cache_data
def load_data():
  orders = pd.read_csv(DATA_DIR / "orders_clean.csv")
  exp = pd.read_csv(DATA_DIR / "experiment_assignment.csv")
  stores = pd.read_csv(DATA_DIR / "stores.csv")
  rider_hr = pd.read_csv(DATA_DIR / "cost_rider_by_hour.csv")
  with open(DATA_DIR / "cost_sheet.json", "r", encoding="utf-8") as f:
    cost_sheet = json.load(f)

  orders["created_ist"] = pd.to_datetime(orders["created_ist"], format="ISO8601")
  orders["order_date_ist"] = pd.to_datetime(orders["order_date_ist"]).dt.date

  valid = orders[~orders["is_test"].fillna(False)].copy()
  delivered = valid[valid["status"] == "DELIVERED"].copy()

  rider_map = dict(
      zip(rider_hr["hour"].astype(int), rider_hr["rider_cost_per_order"])
  )
  delivered["rider_cost"] = delivered["order_hour_ist"].map(rider_map)

  gm_rate = float(cost_sheet["gross_margin_on_goods"])
  pkg_cost = float(cost_sheet["packaging_cost_per_order"])
  night_store_cost_per_night = float(
      cost_sheet["night_store_cost_per_store_per_night_inr"]
  )

  delivered["net_revenue"] = (
      gm_rate * (delivered["gmv"] - delivered["discount"])
      + delivered["delivery_fee"]
  )
  delivered["margin_before_store"] = (
      delivered["net_revenue"] - delivered["rider_cost"] - pkg_cost
  )

  # Night delivery launched 28 Sep 2026 (questions.md)
  launch_date = pd.Timestamp("2026-09-28").date()
  end_date = delivered["order_date_ist"].max()
  num_nights = (end_date - launch_date).days + 1

  night_store_mask = pd.Series(False, index=stores.index)
  for col in stores.columns:
    if "night" in col.lower() or "owl" in col.lower():
      if stores[col].dtype == bool:
        night_store_mask = night_store_mask | stores[col].fillna(False)
      else:
        night_store_mask = night_store_mask | stores[col].astype(
            str
        ).str.lower().isin(["true", "1", "yes"])
  if night_store_mask.sum() > 0:
    night_store_count = int(
        stores.loc[night_store_mask, "store_id"].nunique()
    )
  else:
    night_store_count = int(valid[valid["is_night"]]["store_id"].nunique())

  total_night_store_cost = (
      night_store_count * num_nights * night_store_cost_per_night
  )
  night_deliv_count = int((delivered["is_night"] & (delivered["order_date_ist"] >= launch_date)).sum())
  night_store_cost_per_order = (
      total_night_store_cost / night_deliv_count
      if night_deliv_count > 0
      else 0.0
  )

  delivered["store_cost_allocated"] = np.where(
      delivered["is_night"], night_store_cost_per_order, 0.0
  )
  delivered["contribution_margin"] = (
      delivered["margin_before_store"] - delivered["store_cost_allocated"]
  )
  delivered["on_time"] = (
      delivered["delivered_minutes"] <= delivered["promised_minutes"]
  )
  delivered["hour_band"] = np.where(
      delivered["is_night"], "Night (00:00-04:00 IST)", "Day (04:00-24:00 IST)"
  )

  refunds = valid[valid["status"] == "REFUNDED"]
  ref_by_id = refunds.groupby(refunds["order_id"].str.replace(r"-R$", "", regex=True))["gmv"].sum().abs()
  delivered["refund_gmv"] = delivered["order_id"].map(ref_by_id).fillna(0)

  group_col = [
      c
      for c in exp.columns
      if "group" in c.lower() or "arm" in c.lower() or "treat" in c.lower()
  ][0]
  delivered = delivered.merge(
      exp[["customer_id", group_col]], on="customer_id", how="left"
  )
  delivered[group_col] = delivered[group_col].fillna("Unassigned")

  return valid, delivered, group_col


valid, df, group_col = load_data()

st.title("Zippto Night Owl — Performance & Unit Economics")

# Sidebar filters
st.sidebar.header("Filters")
cities = sorted(df["city_clean"].dropna().unique().tolist())
sel_cities = st.sidebar.multiselect("City", cities, default=cities)

bands = ["Night (00:00-04:00 IST)", "Day (04:00-24:00 IST)"]
sel_bands = st.sidebar.multiselect("Hour Band", bands, default=bands)

weeks = sorted(df["week_num"].dropna().unique().tolist())
sel_weeks = st.sidebar.multiselect("Week", weeks, default=weeks)

groups = sorted(df[group_col].dropna().unique().tolist())
sel_groups = st.sidebar.multiselect("Experiment Group", groups, default=groups)

filt = df[
    df["city_clean"].isin(sel_cities)
    & df["hour_band"].isin(sel_bands)
    & df["week_num"].isin(sel_weeks)
    & df[group_col].isin(sel_groups)
].copy()

cust_order_counts = filt.groupby("customer_id")["order_id"].nunique()
repeat_rate = (
    (cust_order_counts >= 2).mean() * 100 if len(cust_order_counts) > 0 else 0.0
)

total_gmv = float(filt["gmv"].sum()) if len(filt) else 0.0
aov_val = float(filt["gmv"].mean()) if len(filt) else 0.0
margin_val = float(filt["contribution_margin"].mean()) if len(filt) else 0.0
ontime_val = float(filt["on_time"].mean() * 100) if len(filt) else 0.0

c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric("Delivered Orders", f"{len(filt):,}")
c2.metric("GMV", fmt_inr_short(total_gmv), help=f"Exact: ₹{total_gmv:,.2f}")
c3.metric("AOV", f"₹{aov_val:,.2f}")
c4.metric("Margin / Order", f"₹{margin_val:,.2f}")
c5.metric("Repeat Rate", f"{repeat_rate:.2f}%")
c6.metric("On-Time %", f"{ontime_val:.2f}%")

launched = filt[filt["order_date_ist"] >= pd.Timestamp("2026-09-28").date()]
by_band = launched.groupby("is_night")["contribution_margin"].mean()
d1, d2 = st.columns(2)
d1.metric("Day margin / order (since 28 Sep)", f"₹{by_band[False]:,.2f}" if False in by_band else "n/a")
d2.metric("Night margin / order (since 28 Sep)", f"₹{by_band[True]:,.2f}" if True in by_band else "n/a")

left, right = st.columns(2)
with left:
  st.subheader("GMV & Margin / Order by City")
  city_tbl = (
      filt.groupby("city_clean", as_index=False)
      .agg(
          orders=("order_id", "count"),
          gmv_inr=("gmv", "sum"),
          aov_inr=("gmv", "mean"),
          margin_per_order_inr=("contribution_margin", "mean"),
          on_time_pct=("on_time", lambda s: s.mean() * 100),
      )
      .sort_values("gmv_inr", ascending=False)
  )
  city_tbl[["gmv_inr", "aov_inr", "margin_per_order_inr", "on_time_pct"]] = (
      city_tbl[
          ["gmv_inr", "aov_inr", "margin_per_order_inr", "on_time_pct"]
      ].round(2)
  )
  st.dataframe(city_tbl.rename(columns={"city_clean": "City", "orders": "Orders", "gmv_inr": "GMV (₹)",
      "aov_inr": "AOV (₹)", "margin_per_order_inr": "Margin / order (₹)", "on_time_pct": "On-time %"}),
      use_container_width=True, hide_index=True)
  st.bar_chart(city_tbl.set_index("city_clean")["gmv_inr"], x_label="City", y_label="GMV (₹)")

with right:
  st.subheader("Weekly Trend (GMV & Margin / Order)")
  wk_tbl = filt.groupby("week_num", as_index=False).agg(
      orders=("order_id", "count"),
      gmv_inr=("gmv", "sum"),
      margin_per_order_inr=("contribution_margin", "mean"),
  )
  wk_tbl[["gmv_inr", "margin_per_order_inr"]] = wk_tbl[
      ["gmv_inr", "margin_per_order_inr"]
  ].round(2)
  st.dataframe(wk_tbl.rename(columns={"week_num": "Week", "orders": "Orders", "gmv_inr": "GMV (₹)",
      "margin_per_order_inr": "Margin / order (₹)"}), use_container_width=True, hide_index=True)
  st.line_chart(wk_tbl.set_index("week_num")["gmv_inr"], x_label="Week", y_label="GMV (₹)")
  st.line_chart(wk_tbl.set_index("week_num")["margin_per_order_inr"], x_label="Week", y_label="Margin / order (₹)")

st.subheader("Order Drill-Down")
drill_city = st.selectbox("Drill down into city", ["All"] + sel_cities)
drill_df = filt if drill_city == "All" else filt[filt["city_clean"] == drill_city]
cols_show = [
    c
    for c in [
        "order_id",
        "created_ist",
        "city_clean",
        "hour_band",
        "week_num",
        group_col,
        "gmv",
        "discount",
        "delivery_fee",
        "rider_cost",
        "store_cost_allocated",
        "contribution_margin",
        "promised_minutes",
        "delivered_minutes",
    ]
    if c in drill_df.columns
]
st.divider()
st.subheader("A/B Experiment Comparison (Control vs. Free Delivery)")

st.caption("All assigned users, delivered night orders since 28 Sep. Sidebar filters do not apply here.")
t = ab_stats(df)
labels = {"users": "Assigned users", "conv": "Night conversion (%)", "per_user": "Night orders / user",
          "aov": "Night AOV (₹)", "fee": "Avg delivery fee (₹)", "margin_order": "Margin before store cost / order (₹)",
          "margin_user": "Margin before store cost / user (₹)"}
ab_tbl = pd.DataFrame(t).loc[list(labels)].rename(index=labels).round(4)
ab_left, ab_right = st.columns([1.2, 1])
with ab_left:
  st.dataframe(ab_tbl, use_container_width=True)
with ab_right:
  st.caption("Night orders per assigned user")
  st.bar_chart(pd.DataFrame({"Night orders / user": [t[g]["per_user"] for g in ("control", "free_delivery")]},
                            index=["control", "free_delivery"]))

st.dataframe(drill_df[cols_show].head(200), use_container_width=True, hide_index=True)

st.divider()
st.subheader("Do night users order more during the day? (Bonus)")
st.dataframe(halo_table(df), use_container_width=True)
st.caption("All 16 weeks, all cities. This compares different customers, so it does not show cause and effect.")

st.subheader("4-week night demand forecast (Bonus)")
actual, fc = night_forecast(df)
chart = pd.concat([actual.rename("Actual"), fc.set_index("Week")[["Linear trend", "4-week average"]]], axis=1)
st.line_chart(chart, x_label="Week", y_label="Delivered night orders")
st.dataframe(fc, use_container_width=True, hide_index=True)
st.caption("Based on only 8 weeks (9 to 16), so treat it as a rough guide. Sidebar filters do not apply.")

st.divider()
st.subheader("Ask the Data (Bonus)")
user_q = st.text_input(
    "Ask a question about the dataset",
    placeholder="e.g., margin in Gurugram, night repeat rate, daytime halo, forecast, or A/B lift",
)
if user_q:
  st.markdown(answer_data_question(user_q, df, valid))