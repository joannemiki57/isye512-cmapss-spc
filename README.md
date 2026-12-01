# SPC Monitoring of Jet Engine Degradation (NASA C-MAPSS)

ISyE 512 (Inspection, Quality Control and Reliability), Fall 2026, Group 9

How early can control charts flag engine degradation before failure, and which chart works best?

## Dataset

- NASA C-MAPSS turbofan engine degradation simulation (Saxena et al., PHM08)
- Subset FD001, one operating condition, one fault mode (HPC degradation)
- `train_FD001.txt`: 100 engines run to failure (20,631 cycles), 21 sensors per cycle
- `test_FD001.txt`: 100 engines cut off before failure
- `RUL_FD001.txt`: true remaining life of each test engine, used to check our charts
- Data is not committed. See [data/README.md](data/README.md)

## Method

**Sensor screening**
- Drop 7 constant sensors (s1, s5, s6, s10, s16, s18, s19)
- Drop 4 speed sensors. s9 and s14 trend in opposite directions across engines. s8 and s13 have the weakest trend and duplicate each other
- Keep 10 sensors (s2, s3, s4, s7, s11, s12, s15, s17, s20, s21)

**Health index**
- Phase I = each engine's own first 30 cycles (engines start with different wear, 0.6 to 1.5 sigma apart)
- z = (x - engine's Phase I mean) / fleet sigma, with sigma = pooled MR-bar / 1.128
- Flip the sign of s7, s12, s20, s21 (they fall as the engine wears) so higher always means worse
- Health index (HI) = mean of the 10 signed z, divided again by its own MR-bar / 1.128
- Test engines use the train sigma and signs, plus their own first 30 cycles

**Phase I checks**
- Normal probability plot close to a straight line
- Lag-1 autocorrelation about 0 (-0.07 to -0.01)
- 0.07% to 0.5% of Phase I points beyond 3 sigma

**Phase II charts** (one-sided upper, cycle 31 to failure)
- Individuals chart (3 sigma) with moving range
- Xbar-R, n = 5 consecutive cycles
- CUSUM, k = 0.5, h = 5
- EWMA, lambda = 0.2, L = 3 and lambda = 0.1, L = 2.7
- Lead time = failure cycle - first alarm cycle

**Reliability**
- Weibull fit of the 100 train failure cycles

## Results

**Median lead time on 100 train engines (cycles before failure)**

| | Shewhart I | Xbar n=5 | CUSUM | EWMA 0.2 | EWMA 0.1 |
|---|---|---|---|---|---|
| s11 (best single sensor) | 88 | 97 | 116 | 116 | 123 |
| Health index | 123 | 125 | 136 | 136 | 138 |

- CUSUM and EWMA alarm earlier than Shewhart charts, about 20 to 30 cycles on single sensors and 11 to 15 cycles on the health index
- Health index alarms earlier than any single sensor
- Every engine was flagged before failure by every chart
- Simulated in-control ARL (one-sided): Shewhart 740, CUSUM 952, EWMA 0.2 1057

**Early alarms are real degradation, not false alarms**
- Fleet mean HI rises from 0.16 sigma (10 to 20% of life) to 1.07 sigma (30 to 40%) and 14 sigma (last 10%)
- All 100 engines show a rising HI over the first half of life

**Two-level EWMA rule (lambda = 0.2)**
- Warning, L = 3. Degradation has started, about 136 cycles before failure
- Action, EWMA above 6.25 sigma. Largest threshold that still gives every train engine at least 20 cycles. Median 42 cycles before failure
- In Minitab, the action limit is L = 18.75 (Minitab L is a multiple of the EWMA sd, 0.333 sigma)

**Test set check of the action limit (100 engines)**
- Engines with true RUL of 20 or less: 16 of 16 flagged
- Engines with true RUL above 100: 0 of 33 flagged
- True lead time of action alarms: min 23, median 47 cycles
- Accuracy for "needs maintenance within 30 cycles": 92% (24 TP, 1 FN, 7 FP, 68 TN). All 7 FP had 34 to 54 cycles left

**Engine life**
- Weibull beta = 4.4, eta = 225, B10 = 135 cycles
- beta above 1 means wear-out (increasing hazard)

## Figures

| File | Content |
|---|---|
| `fig1_sensor_trends.png` | 4 sensors for all engines, aligned at failure |
| `fig2_example_engine_1_charts.png` | All charts for engine 1 |
| `fig2_example_engine_30_charts.png` | All charts for engine 30, a typical engine |
| `fig3_leadtime_comparison.png` | Lead time by chart, and by sensor and chart |
| `fig4_test_validation.png` | Test engines alarmed vs true RUL |
| `fig5_phase1_and_life.png` | Phase I normality and Weibull fit |
| `fig6_action_limit_and_drift.png` | Choosing the action limit, HI by share of life |

Engine 1 is a weak example for comparing charts. A single spike at cycle 63 trips the Shewhart chart early. Engine 30 shows the usual pattern.

## Repository

```
data/              FD001 files go here (not committed)
docs/              proposal and team plan
src/spc_pipeline.py   full analysis
results/
  figures/         all figures
  tables/          CSV outputs
  team_handoff/    Excel workbook with HI for Excel and Minitab users
  key_results.json headline numbers
```

**Main tables**
- `sensor_screening.csv`: why each sensor was kept or dropped
- `phase1_diagnostics.csv`: autocorrelation, share beyond 3 sigma, between-engine spread
- `train_alarms_per_engine.csv`: first alarm and lead time per engine, sensor and chart
- `train_leadtime_summary.csv`: detection rate and lead time summary
- `action_threshold_sweep.csv`: lead time for each EWMA threshold
- `test_two_level_alarms.csv`: warning and action alarms for each test engine

## How to run

```bash
pip install -r requirements.txt
python src/spc_pipeline.py
```

Runs in about 10 seconds. Tested with Python 3.9.

## Limitations

- Simulated data, not real engines
- Subgroups of 5 consecutive cycles are our choice, not a natural rational subgroup
- Sensor directions come from the train data, so all charts are one-sided
- Phase I means come from only 30 points, so the real in-control ARL is likely lower than simulated
- FD002 to FD004 (several operating conditions, two fault modes) not analyzed yet

## Reference

A. Saxena, K. Goebel, D. Simon, N. Eklund, "Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation," PHM08, Denver, CO, 2008.
