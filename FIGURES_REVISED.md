# Figures — Revised Final Decisions

## Corrected figures

- `images/traffic_b7a_breakdown_definition_counts_log.png` — one log-scale chart replaces the duplicate linear count charts.
- `images/traffic_b7a_threshold_counts_stable.png` — retitled to reflect the actual stability of event counts.
- `images/traffic_b7a_leave_one_out_ranges.png` — independent dots/ranges; no connecting line between unrelated statistics.
- `images/traffic_b7a_episode_speed_heatmaps_grid.png` — six corridor episodes in a readable 2×3 grid with shorter titles and fewer x ticks.
- `images/traffic_b7a_duration_by_start_period_merge_sensitivity.png` — replaces the old 170/50/45 chart with the actual 0/5/10/15-minute challenge test.
- `images/traffic_b7a_recovery_survival_with_origin.png` — recovery survival now explicitly begins at 1.0 at time zero.
- `images/traffic_b7a_abrupt_onset_dates_integer_ticks.png` — onset-date counts use whole-number y-axis ticks.

## Excluded from presentation

- Original raw onset-hour count chart.
- Original duplicate breakdown-count chart.
- Lane-difference audit plot.
- Product-limit breakdown-probability plot.

The pipeline writes these figures to `images/` with underscore `.png` names. The published page uses renamed hyphen `.webp` copies in `images/` (for example `traffic_b7a_leave_one_out_ranges.png` → `traffic-b7a-leave-one-out-ranges.webp`).

The superseded Batch 5 Part 1 control chart (`traffic_b5p1_preconditions_vs_controls`) is not used; Figure 5 on the page is the Batch 7B free-flow control comparison.
