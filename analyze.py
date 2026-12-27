"""Calculates the 12 answers from orders_clean.csv using the definitions in questions.md.
Run in the project folder:  python clean_data.py, then python analyze.py   (writes answers_output.txt)"""
import json, sys
import numpy as np
import pandas as pd

LOG = open("answers_output.txt", "w", encoding="utf-8")
def say(*a):
    t = " ".join(str(x) for x in a); print(t); LOG.write(t + "\n")

LAUNCH = pd.Timestamp("2026-09-28", tz="Asia/Kolkata")
START = pd.Timestamp("2026-08-03", tz="Asia/Kolkata")

# Cleaning is done in clean_data.py; run that first
o = pd.read_csv("orders_clean.csv", low_memory=False)
stores = pd.read_csv("stores.csv")
exp = pd.read_csv("experiment_assignment.csv")
rider = pd.read_csv("cost_rider_by_hour.csv")
cost = json.load(open("cost_sheet.json", encoding="utf-8"))
o["ts"] = pd.to_datetime(o["created_ist"], format="ISO8601")
o["test"] = o["is_test"].astype(str).str.lower().eq("true")
o["refund"] = o["status"].eq("REFUNDED")

# The raw file is read only to count what cleaning changed (questions 10 and 11)
raw = pd.read_csv("orders.csv", usecols=["created_at"])
removed = len(raw) - len(o)
utc_rows = raw["created_at"].astype(str).str.strip().str.endswith("Z").sum()

say("=== CHECKS ===")
say("Unmapped city rows:", o["city_clean"].isna().sum())
say("Status counts:", o["status"].value_counts().to_dict())

d = o[~o["test"]]
orders = d[d["status"] == "DELIVERED"].copy()
refunds = d[d["refund"]]
ref_by_id = refunds.groupby(refunds["order_id"].str.replace(r"-R$", "", regex=True))["gmv"].sum().abs()
say("Refunded order_ids with no DELIVERED original:", (~ref_by_id.index.isin(orders["order_id"])).sum())

orders["refund_gmv"] = orders["order_id"].map(ref_by_id).fillna(0)
orders["hour"] = orders["ts"].dt.hour
orders["night"] = orders["hour"] < 4
orders["week"] = (orders["ts"] - START).dt.days // 7 + 1
orders["on_time"] = orders["delivered_minutes"] <= orders["promised_minutes"]
p = orders[orders["ts"] >= LAUNCH].copy()

night_stores = stores[stores["night_enabled"].astype(str).str.lower() == "true"]["store_id"]
nights = (p["ts"].max().date() - LAUNCH.date()).days + 1
store_cost = len(night_stores) * nights * cost["night_store_cost_per_store_per_night_inr"]
p["before_store"] = (cost["gross_margin_on_goods"] * (p["gmv"] - p["discount"].fillna(0))
    + p["delivery_fee"].fillna(0)
    - p["hour"].map(dict(zip(rider["hour"], rider["rider_cost_per_order"])))
    - cost["packaging_cost_per_order"])
n_night = p["night"].sum()
p["margin"] = p["before_store"] - np.where(p["night"], store_cost / n_night, 0)
g = p.groupby("night")
lab = {False: "day", True: "night"}
def two(x): return " | ".join(f"{lab[k]} {v:,.2f}" for k, v in x.items())

say("\n=== THE 12 ANSWERS ===")
say("Q1 delivered orders (16 weeks):", f"{len(orders):,}")
net = p.groupby("city_clean").apply(lambda x: x["gmv"].sum() - x["refund_gmv"].sum()).sort_values(ascending=False)
say("Q2 net GMV by city since launch:", " | ".join(f"{c} {v:,.2f}" for c, v in net.items()))
say(f"Q3 night share %: {p['night'].mean()*100:.2f}")
say("Q4 AOV:", two(g["gmv"].mean()))
say("Q5 on-time %:", two(g["on_time"].mean() * 100))
say("Q6 margin per order:", two(g["margin"].mean()))
city = p[p["night"]].groupby("city_clean")["margin"].mean().sort_values()
say("Q7 night margin by city (worst first):", " | ".join(f"{c} {v:.2f}" for c, v in city.items()))
c = p[p["night"]].groupby("customer_id")["order_id"].nunique()
say(f"Q8 night repeat %: {(c >= 2).mean()*100:.2f} ({(c >= 2).sum():,} of {len(c):,})")
say("Q9 refund rate %:", two(g["refund_gmv"].sum() / g["gmv"].sum() * 100))
say("Q10 duplicate rows removed:", removed)
say("Q11 raw UTC rows:", utc_rows)
u = exp.set_index("customer_id")
u["n"] = c.reindex(u.index).fillna(0)
a = u.groupby("experiment_group")["n"].agg(["count", "mean", "var"])
x, y = a.loc["control"], a.loc["free_delivery"]
diff = y["mean"] - x["mean"]
se = np.sqrt(x["var"] / x["count"] + y["var"] / y["count"])
say(f"Q12 night orders/user: free {y['mean']:.4f} | control {x['mean']:.4f} | lift {diff/x['mean']*100:.2f}%"
    f" | 95% CI [{diff-1.96*se:.4f}, {diff+1.96*se:.4f}] | z {diff/se:.2f}")

say("\n=== EXTRAS ===")
per_store = n_night / (len(night_stores) * nights)
before = p.loc[p["night"], "before_store"].mean()
say(f"Store nights {len(night_stores)*nights} ({nights} nights), last order {p['ts'].max()}")
say(f"Night margin before store cost {before:.2f} | store cost/order {store_cost/n_night:.2f}")
say(f"Orders per store-night {per_store:.1f} | break-even {cost['night_store_cost_per_store_per_night_inr']/before:.1f}")
say("Night orders at non-night stores:", (p["night"] & ~p["store_id"].isin(night_stores)).sum())
say("Median night AOV:", round(p.loc[p["night"], "gmv"].median(), 2))
w = p[p["night"]].merge(exp, on="customer_id")
gc = "experiment_group"
wk = w.groupby(["week", gc]).size().unstack(fill_value=0)
wk = wk / exp[gc].value_counts()
wk["lift_%"] = (wk["free_delivery"] / wk["control"] - 1) * 100
say("Weekly night orders per user:\n" + wk.round(4).to_string())
say("Weekly night orders:\n" + p[p["night"]].groupby("week").size().to_string())
day = orders[~orders["night"]].groupby("customer_id").size()
users = pd.Index(orders["customer_id"].unique())
h = pd.DataFrame({"day_orders": day.reindex(users).fillna(0), "night_user": users.isin(c.index)}, index=users)
say("Daytime orders per customer (all 16 weeks):\n" + h.groupby("night_user")["day_orders"].agg(["count", "mean"]).to_string())
full = p[p["night"] & p["week"].between(9, 16)].groupby("week").size()
slope, icpt = np.polyfit(full.index, full.values, 1)
say("Forecast weeks 17-20 (trend):", [round(slope * k + icpt) for k in range(17, 21)], "| 4-week average:", round(full.tail(4).mean()))
