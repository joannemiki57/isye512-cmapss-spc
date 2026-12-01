# Data

Put these three files from the NASA C-MAPSS download in this folder.

- `train_FD001.txt`
- `test_FD001.txt`
- `RUL_FD001.txt`

Source: NASA Prognostics Center of Excellence Data Set Repository, "CMAPSS Jet Engine Simulated Data".

Format: space separated, no header, 26 columns (unit, cycle, 3 operational settings, sensors s1 to s21). Some rows end with trailing spaces, which can add 1 or 2 empty columns when opened in Excel or pandas. The pipeline keeps only the first 26.
