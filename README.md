# When Traffic Breaks Down

How does an abrupt speed drop differ from sustained congestion, and where does congestion form, spread and clear on eastbound I-10?

**Full write-up:** https://srw-data-portfolio.pages.dev/projects/traffic-congestion.html

## Data

Caltrans PeMS supplied five-minute detector records for District 7 from February through May 2026: 120 daily files totaling about 2.2 GB. The analysis used fully observed intervals from five adjacent mainline stations covering about 1.2 miles, from Vincent through Lark Ellen to Azusa. PeMS can report estimated speeds even when no lanes contributed observations, so rows were filtered on observed coverage rather than on whether a value was present.

## Methods

- Compared three definitions using sustained low speed, an abrupt drop at one station, and a persistent speed difference between neighboring stations.
- Tested how congestion duration changed when brief recoveries were merged or individual stations or dates were removed.
- Used Kaplan–Meier estimation to account for episodes still congested when observation ended.

## Key findings

- The three definitions identified 1,457 sustained congestion events, 10 abrupt drops and 7 Caltrans-rule detections.
- Lark Ellen to Azusa 1 had 172 persistent runs with a queue upstream and free flow downstream. The next-highest station pair had 36.
- With no gaps merged, episodes starting between 10:00 and 14:59 had a median duration of about 170 minutes. Morning and late-afternoon starts had medians around 50 minutes.

## Repository contents

- `download_pems.py` and `pems_file_list.txt` — download the daily PeMS station files.
- `prepare_traffic.py` — prepares detector records, identifies events and runs sensitivity checks.
- `srw-charts.mplstyle` — chart style used by the script.
- `METHODS_REVISED.md`, `RESULTS_REVISED.md`, `LIMITATIONS.md` — corridor selection, event definitions, findings and constraints on interpretation.
- `audit_reports/` — outputs from each analysis and audit stage.
- `images/` — figures.

The raw PeMS files and the District 7 station metadata (`d07_text_meta_2023_12_22.txt`) are not included. Both are available from the PeMS Data Clearinghouse with a free account.

## How to run

1. Download the daily District 7 station files (`.txt.gz`) into `station_5min/` with `download_pems.py`, and place `d07_text_meta_2023_12_22.txt` in the repository root.
2. Use Python with NumPy, pandas, Matplotlib and PyArrow. Keep `srw-charts.mplstyle` beside `prepare_traffic.py`.
3. To prepare raw data, set `RUN_PREPARATION = True` and `RUN_BIG_C_FOLLOWUP_CHECKS = False`, then run `python prepare_traffic.py` from the repository root. Later stages use outputs from earlier stages.

Leave `RUN_BATCH_7_PART_1` off: it regenerates the documentation files from first-pass results and overwrites them.

## Limitations

- The study covers one five-station corridor over four months, limiting generalization to other freeways and seasons.
- Four of the ten abrupt drops occurred on March 2, limiting the number of independent dates available to study how congestion spreads.
- The detector records do not establish whether incidents, weather or changes in demand caused a breakdown.
