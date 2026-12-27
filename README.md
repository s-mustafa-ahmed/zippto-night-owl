# Zippto Night Owl: are late-night orders making or losing money?

Data analyst project on 16 weeks of orders for a 10-minute grocery app. Night delivery (00:00 to 04:00 IST) launched on 28 September 2026 with a free-delivery experiment.

**Live dashboard:** https://zippto-night-owl-hhwvbnz3borrysdpfcazpa.streamlit.app/

**Report and CFO memo:** https://docs.google.com/document/d/1QEAAPWPD4WOeErWxdqdpzTfN0CzZqpa7GsqBN7bHef4/edit?usp=sharing

## Findings

- Night orders lose ₹21.52 each after launch; day orders make ₹97.17.
- Night stores average 32.7 orders a night and need 47.2 to break even.
- Free delivery raised night orders per user by 14.85%, but margin before store cost per user fell from ₹40.30 to ₹27.82.
- The order lift faded from 36.6% in week 9 to zero in week 16.

**Recommendation:** end night free delivery and do not add night stores.

## Files

| File | Purpose |
| --- | --- |
| `clean_data.py` | Cleans `orders.csv` into `orders_clean.csv` |
| `analyze.py` | Answers the 12 business questions |
| `report_checks.py` | Data quality, unit economics and experiment figures for the report |
| `bonus_analysis.py` | Daytime halo and 4-week night demand forecast |
| `app.py` | Streamlit dashboard with an "Ask the Data" box |

Data files: `orders.csv`, `orders_clean.csv`, `experiment_assignment.csv`, `stores.csv`, `cost_rider_by_hour.csv`, `cost_sheet.json`.

## How to run

```bash
pip install -r requirements.txt
python clean_data.py
python analyze.py
python report_checks.py
python bonus_analysis.py
streamlit run app.py
```
