# Project Proposal (Group 9)

**Topic**
- SPC monitoring of jet engine degradation for early maintenance warning

**Dataset**
- NASA C-MAPSS turbofan engine simulation (public, NASA Prognostics Data Repository)
- Subset FD001, 100 engines run to failure, 21 sensors recorded every cycle
- Separate test set of 100 engines with true remaining life, used to check our charts

**Question**
- How early can control charts flag degradation before failure, and which chart works best?

**Approach**
- Drop 11 uninformative sensors, keep 10, combine them into one health index
- Phase I baseline from each engine's first 30 cycles
- Phase II monitoring with I-MR, Xbar-R (5 consecutive cycles), CUSUM and EWMA
- Compare lead time (failure cycle minus first alarm) and false alarms
- Weibull fit of engine life for the reliability part

**Pilot results**
- CUSUM and EWMA alarm earlier than Shewhart charts (20 to 30 cycles on single sensors, 11 to 15 on the health index)
- Health index beats every single sensor (median lead 136 cycles vs 116)
- Two-level rule, EWMA 3 sigma as early warning and 6.25 sigma as maintenance action (median lead 42 cycles)
- Test set check, all 16 engines within 20 cycles of failure flagged, none of the 33 with more than 100 cycles left

**Limitations**
- Simulated data
- Subgroups are consecutive cycles, chosen by us
- Sensor direction set from training data
