# Team Plan

Presentation 12/3 (10 min, everyone presents one part). Report and peer evaluation due 12/8.

Fleet-wide numbers (100 engines) come from `src/spc_pipeline.py`. Redoing 100 engines one by one in Minitab is not needed. Use Minitab for the example engine charts and the Weibull fit.

**Shared file**: `results/team_handoff/cmapss_fd001_health_index.xlsx`
- `train_HI`, `test_HI`: signed z for 10 sensors and the health index (HI) for every cycle
- `parameters`: sensor signs, fleet sigma, HI sigma
- `engine_life`: 100 failure cycles
- `test_fleet`: true RUL, warning and action alarm cycles for each test engine

**Settings everyone uses**
- Phase I = each engine's own cycles 1 to 30
- HI is already scaled so Phase I mean = 0 and sigma = 1. In Minitab, enter mean 0 and sigma 1 as known values
- All charts one-sided upper (higher HI = worse)
- CUSUM k = 0.5, h = 5. EWMA lambda = 0.2, warning L = 3, action L = 18.75 (same as 6.25 sigma)
- Example engines: 1 and 30. Engine 30 shows the usual gap between charts. Engine 1 has a spike at cycle 63 that trips the Shewhart chart early

## Member 1. Motivation, data, health index (slides 1 and 2)
- Problem statement, why early maintenance warning matters
- Dataset overview (train, test, RUL files)
- Sensor screening from `sensor_screening` (7 constant, 4 weak or inconsistent, 10 kept)
- How the HI is built
  - z = (x - engine's own Phase I mean) / fleet sigma
  - flip sign of s7, s12, s20, s21
  - average the 10, then divide by the HI sigma from Phase I moving ranges
- Pipeline diagram: 21 sensors, 10 sensors, health index, SPC alarms
- Chart for engine 1: noisy s11 next to the smoother HI

## Member 2. Phase I and Shewhart charts (slides 3 and 4)
- Phase I idea: cycles 1 to 30, subgroups of 5 consecutive cycles
- Phase I checks from `fig5_phase1_and_life.png` and `phase1_diagnostics.csv` (normal, no autocorrelation, 0.23% beyond 3 sigma)
- Minitab I-MR and Xbar-R on HI for engine 30 (and 1), first alarm marked
- Fleet numbers from `train_leadtime_summary.csv`: median lead 123 (I chart) and 125 (Xbar)
- False alarms: report simulated in-control ARL (I chart 740) rather than counting alarms inside cycles 1 to 30, since those cycles set the limits

## Member 3. CUSUM, EWMA, comparison (slides 5 and 6)
- Minitab CUSUM and EWMA on HI for engine 30, same axis as Member 2
- Engine 30: Shewhart alarms at 81, CUSUM at 65, EWMA at 66
- Comparison table from `train_leadtime_summary.csv`

| | Shewhart I | Xbar | CUSUM | EWMA |
|---|---|---|---|---|
| s11 | 88 | 97 | 116 | 116 |
| HI | 123 | 125 | 136 | 136 |

- Message: CUSUM and EWMA are earlier (20 to 30 cycles on one sensor, 11 to 15 on HI), and HI is earlier than any single sensor
- Boxplot and heatmap: `fig3_leadtime_comparison.png`

## Member 4. Validation, reliability, recommendation (slides 7 and 8)
- Minitab Weibull on `engine_life` (Stat > Reliability/Survival > Distribution Analysis (Right Censoring) > Parametric Distribution Analysis). Expect beta about 4.4, eta about 225, B10 about 135
- Two-level rule chosen in `fig6_action_limit_and_drift.png`
- Test results from `test_fleet`
  - true RUL 20 or less: 16 of 16 flagged
  - true RUL above 100: 0 of 33 flagged
  - action alarms came at least 23 cycles (median 47) before true failure
  - 92% accuracy for "needs maintenance within 30 cycles"
- Decision table
  - warning (EWMA L = 3): degradation started, plan inspection and order parts
  - action (EWMA above 6.25 sigma): schedule maintenance, about 40 cycles left on average
- Limitations and conclusion
