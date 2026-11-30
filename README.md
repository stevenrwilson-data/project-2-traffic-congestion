# Traffic Breakdown and Congestion Dynamics on an I-10 East Corridor

> **Status (2026-10-15):** under revision after a full audit. Numbers below match the published page. The t−5 event/control comparison and the Episode 1 and Episode 3 propagation results are pending data checks D8–D10 (`RUN_BIG_C_FOLLOWUP_CHECKS` in `prepare_traffic.py`).
>
> Do not turn on `RUN_BATCH_7_PART_1`: it regenerates this file and the other docs from first-pass results and overwrites them without warning.

## Overview

This project analyzes congestion and traffic breakdown on a five-station eastbound I-10 corridor in Caltrans District 7 using Caltrans PeMS five-minute station data from February 1–May 31, 2026.

The project separates sustained congestion from abrupt breakdown onset, studies corridor propagation and recovery, and tests the main results for sensitivity to observation thresholds, station choice, date choice, short-gap merging, and propagation windows.

## Data and corridor

- Five physically adjacent eastbound I-10 stations: 717185 Vincent 1, 717190 Vincent 2, 716152 Lark Ellen, 717195 Azusa 1, 717198 Azusa 2 (1.204 miles).
- Final 100%-observed analytical sample: **164,657 rows** and **2,540.1 simultaneous corridor-hours**.
- The 80% and 100% observation thresholds retained exactly the same selected-corridor rows.

## Headline findings

### 1. Sustained congestion and abrupt breakdown are different measurements on this corridor.

**Evidence:** The sustained-state rule produced 1,457 events, the abrupt-drop rule 10, and the Caltrans spatial rule 7.

**Caveat:** The definitions answer different operational questions rather than competing to identify one universal event set.

### 2. Episodes beginning 10:00–14:59 last substantially longer than morning or late-afternoon starts.

**Evidence:** Full-day re-detection (1,462 events): median durations 50 minutes for 05:00–09:59 starts, 170 for 10:00–14:59, 50 for 15:00–19:59. The 10:00–14:59 median rises to 222.5 / 255 / 275 minutes when gaps of 5 / 10 / 15 minutes are merged, and stays above the other periods after every leave-one-station and leave-one-date exclusion. 61% of these episodes are still congested at 15:00 (71% with 15-minute merging).

**Caveat:** Observational; may reflect demand, geometry, incidents, or recurring operational conditions.

### 3. Sustained congestion has a long duration tail.

**Evidence:** Median duration 60 minutes; 90th percentile 355 minutes.

**Caveat:** The sustained-state rule is an operational definition, and some episodes are right-censored.

### 4. The most frequent queue signature is between Lark Ellen and Azusa 1.

**Evidence:** 172 persistent (15-minute) runs with Lark Ellen below 50 mph and Azusa 1 at or above 50 mph, against 36 for the next pair.

**Caveat:** The median speed gap when the signature fires is 9.3 mph, this is the widest station spacing in the corridor, and the Azusa off-ramp lies between the two detectors. Pending check D10.

## Selected quantitative results

- Sustained-congestion events: **1,457** (05:00–20:00 detection); **1,462** (full-day detection).
- Abrupt-drop onsets (≥20 mph drop in 5 minutes, ending below 40 mph): **10**, on six dates; **4** on 2026-03-02.
- Caltrans spatial-rule events: **7**.
- Corridor episodes: **6** (one per date).
- Five minutes before abrupt onset, event / free-flow control medians: speed **58.1 / 63.0 mph**, flow **419 / 423.5 veh/5 min**, occupancy **0.1088 / 0.0873** (Batch 7B; pending D8–D9).

## Robustness

- Short-gap merging (0/5/10/15 minutes) keeps 10:00–14:59 starts longest. The merge code now only bridges gaps whose intervals are all fully observed; the merged medians above come from the earlier code and will update when Batch 7A is rerun.
- Propagation windows (30/60/120 minutes): Episodes 2, 4 and 6 keep their classification; Episodes 3 and 5 change; Episode 1 is observable for only 65 minutes after onset.
- The earlier 15/30/45-minute clustering "robustness" result is withdrawn: no date has onsets far enough apart for the rule to split.

## Repository guide

- `prepare_traffic.py`: analysis pipeline. Each section runs from a `RUN_` switch at the top of the file.
- `download_pems.py`: Clearinghouse downloader.
- `METHODS_REVISED.md`, `RESULTS_REVISED.md`, `FIGURES_REVISED.md`: current methods, results and figure decisions.
- `LIMITATIONS.md`: scope and inferential limitations.
- `METHODS.md`, `RESULTS.md`, `FIGURES.md`: archived first-pass versions, kept for the record; not current.
- `audit_reports/`: batch-by-batch outputs.
- `images/`: figures. The pipeline writes underscore `.png` files; the page uses renamed hyphen `.webp` copies.
