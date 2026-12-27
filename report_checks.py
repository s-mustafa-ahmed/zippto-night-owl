"""Numbers for report sections M1, M2 and M4. Run after clean_data.py."""
import json
import numpy as np
import pandas as pd

raw = pd.read_csv("orders.csv")
o = pd.read_csv("orders_clean.csv", low_memory=False)
exp = pd.read_csv("experiment_assignment.csv")
rider = pd.read_csv("cost_rider_by_hour.csv")
stores = pd.read_csv("stores.csv")
cost = json.load(open("cost_sheet.json"))

print("=== M1 DATA QUALITY ===")
canon = ["Bengaluru", "Mumbai", "Gurugram", "Hyderabad"]
print("Raw rows", len(raw), "| clean rows", len(o))
print("City spellings before", raw["city"].nunique(), "after", o["city_clean"].nunique())
print("Raw rows with non-standard city spelling", (~raw["city"].isin(canon)).sum())
print("Raw UTC rows", raw["created_at"].str.strip().str.endswith("Z").sum())
print("Duplicate rows removed", len(raw) - len(o))
for col in ["status", "is_test"]:
    print(col, "before", raw[col].value_counts().to_dict(), "after", o[col].value_counts().to_dict())
test = o["is_test"].astype(str).str.lower().eq("true")
print("Delivered test orders excluded", (test & o["status"].eq("DELIVERED")).sum())

o["ts"] = pd.to_datetime(o["created_ist"], format="ISO8601")
launch = pd.Timestamp("2026-09-28", tz="Asia/Kolkata")
d = o[~test & o["status"].eq("DELIVERED")].copy()
p = d[d["ts"] >= launch].copy()
p["night"] = p["order_hour_ist"] < 4
p["net_revenue"] = cost["gross_margin_on_goods"] * (p["gmv"] - p["discount"]) + p["delivery_fee"]
p["rider"] = p["order_hour_ist"].map(dict(zip(rider["hour"], rider["rider_cost_per_order"])))
p["packaging"] = cost["packaging_cost_per_order"]
nights = (p["ts"].max().date() - launch.date()).days + 1
store_total = stores["night_enabled"].sum() * nights * cost["night_store_cost_per_store_per_night_inr"]
p["store"] = np.where(p["night"], store_total / p["night"].sum(), 0)
p["margin"] = p["net_revenue"] - p["rider"] - p["packaging"] - p["store"]

print("\n=== M2 UNIT ECONOMICS (per order, since launch) ===")
p["band"] = pd.cut(p["order_hour_ist"], [-1, 3, 5, 21, 23], labels=["00-04", "04-06", "06-22", "22-24"])
cols = ["gmv", "discount", "net_revenue", "rider", "packaging", "store", "margin"]
print(p.groupby("band", observed=True)[cols].mean().round(2).to_string())
print(p.groupby("band", observed=True).size().to_string())
print(p.groupby(["city_clean", "band"], observed=True)["margin"].mean().unstack().round(2).to_string())

print("\n=== M4 RANDOMISATION (before launch) ===")
e = exp.set_index("customer_id")
pre = d[d["ts"] < launch].groupby("customer_id").agg(orders=("order_id", "size"), gmv=("gmv", "sum"))
e = e.join(pre).fillna({"orders": 0, "gmv": 0})
e["aov"] = e["gmv"] / e["orders"].replace(0, np.nan)
city = d.groupby("customer_id")["city_clean"].first()
e["city"] = city.reindex(e.index)

def compare(x, label):
    c, f = x[e["experiment_group"] == "control"].dropna(), x[e["experiment_group"] == "free_delivery"].dropna()
    diff = f.mean() - c.mean()
    se = np.sqrt(c.var() / len(c) + f.var() / len(f))
    print(f"{label}: control {c.mean():.4f} | free {f.mean():.4f} | diff {diff:+.4f} "
          f"| 95% CI [{diff - 1.96 * se:+.4f}, {diff + 1.96 * se:+.4f}] | z {diff / se:.2f}")

n = e["experiment_group"].value_counts()
print(n.to_dict(), "| split z", round((n["free_delivery"] - n.sum() / 2) / np.sqrt(n.sum() / 4), 2))
compare(e["orders"], "Pre-launch orders per user")
compare(e["aov"], "Pre-launch AOV")
print((pd.crosstab(e["city"], e["experiment_group"], normalize="columns") * 100).round(2).to_string())

print("\n=== M4 EFFECTS (night, since launch, per assigned user) ===")
w = p[p["night"]]
g = w.assign(before=w["margin"] + w["store"]).groupby("customer_id").agg(
    orders=("order_id", "size"), gmv=("gmv", "sum"), before=("before", "sum"), margin=("margin", "sum"))
e = e.drop(columns=["orders", "gmv"]).join(g)
compare((e["orders"].notna()).astype(float) * 100, "Conversion %")
e[["orders_n", "before_n", "margin_n"]] = e[["orders", "before", "margin"]].fillna(0)
compare(e["orders_n"], "Night orders per user")
compare(e["before_n"], "Margin before store cost per user")
compare(e["margin_n"], "Contribution margin per user")

# AOV: ratio of two totals, so the standard error is calculated at user level
stats = {}
for name, x in e.groupby("experiment_group"):
    x = x.dropna(subset=["orders"])
    aov = x["gmv"].sum() / x["orders"].sum()
    se = (x["gmv"] - aov * x["orders"]).std() / x["orders"].mean() / np.sqrt(len(x))
    stats[name] = (aov, se)
diff = stats["free_delivery"][0] - stats["control"][0]
se = np.hypot(stats["free_delivery"][1], stats["control"][1])
print(f"AOV: control {stats['control'][0]:.2f} | free {stats['free_delivery'][0]:.2f} | diff {diff:+.2f} "
      f"| 95% CI [{diff - 1.96 * se:+.2f}, {diff + 1.96 * se:+.2f}]")
