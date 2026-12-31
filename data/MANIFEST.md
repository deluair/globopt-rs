# Daily industry portfolio returns

**VERIFIED 2026-12-31** against the local copy of the [Kenneth R. French Data Library daily archive](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/49_Industry_Portfolios_Daily_CSV.zip). See the [portfolio construction notes](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/det_49_ind_port.html). The archive header identifies the October 2026 CRSP vintage. The live link rolls forward.

The extract covers 2000-01-03 through 2026-10-30 inclusive. It contains 6,748 unique trading dates in ascending order and 50 columns including the date. All 49 industry labels and all 330,652 decimal returns were compared with the archive's first daily **value-weighted** section using exact decimal arithmetic. Each staged return times 100 equals the published percentage. No missing sentinels occur in the extract. Data copyright Eugene F. Fama and Kenneth R. French.

| Object | SHA-256 |
|---|---|
| Source ZIP, staged as `regarima-ff49.zip`, member `49_Industry_Portfolios_Daily.csv` | `40f34cf571d1f6ae4aed9474ef4445adfdd06a34f6bd826b5830853d50d68353` |
| Staged `ff49_daily_2000_2026.csv` and decompressed bytes | `b33bf9a4eca813beae2462d85c132370d05588fb1cd495fec8c0e0e8a5021951` |
| [Committed CSV compressed with gzip -n -9](ff49_daily_2000_2026.csv.gz) | `7669d89f280866be3adf11494b3d513ef830010a17d441eb26cf6433fa458817` |

For each industry, the first 22 sessions supply history. Each subsequent date contributes one target and three backward-looking predictors. The complete panel has (6,748 − 22) × 49 = 329,574 usable industry-days. No resampling or replication is used in the timing workload.
