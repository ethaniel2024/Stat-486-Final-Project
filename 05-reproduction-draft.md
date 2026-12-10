# Reproduction Draft — Broadway Box Office Forecasting

**Assignment:** 05 - Reproduction Draft  
**Team:** Scott, Monte, and Ethan  
**Course:** BYU STAT 486 — Fall 2026  
**Route:** C — Build a Dataset and Develop an ML Pipeline  
**Date:** December 3, 2026  

---

## 1. Research Question and Overview

Can historical weekly Broadway box-office data predict a show's gross revenue in the subsequent week? Using a custom dataset scraped from Playbill spanning January 2, 2022, through November 1, 2026, we evaluate whether lagged box-office performance and show characteristics improve one-week-ahead revenue forecasts relative to a naive previous-week persistence baseline. Our primary metric is Mean Absolute Error (MAE) in dollars, with Root Mean Squared Error (RMSE) as a secondary metric.

---

## 2. Reproducible Setup and Run Commands (`uv`)

This repository commits [`pyproject.toml`](pyproject.toml), [`uv.lock`](uv.lock), and [`.python-version`](.python-version) so the entire environment and pipeline can be reproduced identically from the repository root.

### Exact setup commands

```bash
git clone https://github.com/ethaniel2024/Stat-486-Final-Project.git
cd Stat-486-Final-Project
uv sync --frozen
```

### Exact run commands (in order)

1. **Clean the dataset** (produces [`data/processed/Broadway_Data_Clean.csv`](data/processed/Broadway_Data_Clean.csv)):
   ```bash
   uv run python analysis/clean.py
   ```
2. **Train and evaluate models** (reproduces the persistence baseline, Ridge regression, and Random Forest; writes [`results/model_results.md`](results/model_results.md), [`results/model_predictions.csv`](results/model_predictions.csv), and [`results/actual_vs_predicted.png`](results/actual_vs_predicted.png)):
   ```bash
   uv run python analysis/models.py
   ```
3. **Run the error-investigation notebook** (updates cell outputs in [`analysis/explor.ipynb`](analysis/explor.ipynb)):
   ```bash
   uv run jupyter nbconvert --to notebook --execute --inplace analysis/explor.ipynb
   ```

*(Note: Data acquisition from Playbill was performed earlier using [`acquisition/PlaybillScrape.ipynb`](acquisition/PlaybillScrape.ipynb) to generate [`data/raw/Uncleaned_Broadway_Data.csv`](data/raw/Uncleaned_Broadway_Data.csv) and [`data/processed/Broadway_Data.csv`](data/processed/Broadway_Data.csv); those committed datasets are the starting inputs for the reproducible `uv` pipeline above.)*

---

## 3. Data Pipeline and Quality Summary

Each observation represents **one Broadway show during one reporting week** (`Show`, `Week Ending`). Starting from the 7,371-row scraper output ([`data/processed/Broadway_Data.csv`](data/processed/Broadway_Data.csv)), [`analysis/clean.py`](analysis/clean.py) performs:

- Renaming fused column headers (`This Week GrossPotential Gross`, `Avg TicketTop Ticket`, `Seats SoldSeats in Theatre`, `PerfsPreviews`, `TonyNominatedMusical`, etc.).
- Currency stripping and numeric parsing for weekly gross and gross change.
- Regex extraction of `Avg Ticket` and `Top Ticket` from concatenated price strings (e.g., `$129.33$249.00`).
- Comma-aware regex splitting of `Seats Sold` (790–17,334) and `Seats In Theatre` (575–1,926) prior to comma removal.
- Dropping 24 rows missing required identifiers or target values (`Show`, `Theater`, `Week Ending`, or `This Week Gross`).
- Checking for missing weekly calendar gaps (0 missing reporting weeks across the entire span) and duplicate `(Show, Week Ending)` keys (0 duplicates).

### Cleaned dataset quality checks

| Check | Result |
|---|---:|
| Raw input rows | 7,371 |
| Dropped rows (missing identifier/target) | 24 |
| Cleaned rows | 7,347 |
| Distinct shows | 207 |
| Reporting weeks | 253 |
| Date range | January 2, 2022 – November 1, 2026 |
| Missing reporting weeks | 0 |
| Duplicate `(Show, Week Ending)` rows | 0 |
| Missing values in model features / target | 0 |
| Missing values in `Top Ticket` (unused) | 226 |

---

## 4. Evaluation Design and Leakage Prevention

- **Chronological holdout:** Models are trained on pre-2026 observations (`5,778` show-weeks before January 1, 2026) and evaluated on 2026 observations (`1,346` show-weeks from January 4, 2026, through November 1, 2026).
- **Rolling one-week-ahead forecasting:** All predictors are lagged within each `Show` and require the immediately preceding observation to occur **exactly 7 days earlier** (`Days_Between == 7`).
- **Imputation hygiene:** Any missing optional lag values (`Lag2_Gross`, `Lag1_Avg_Ticket`) are imputed using the **training-set median only** after the chronological split, ensuring no future information leaks into training or scaling.

### Predictors used

| Feature | Description |
|---|---|
| `Lag1_Gross` | Show's weekly gross 1 week prior |
| `Lag2_Gross` | Show's weekly gross 2 weeks prior |
| `Lag1_Avg_Ticket` | Average ticket price 1 week prior |
| `Lag1_Pct_Cap` | Percent of theater capacity sold 1 week prior |
| `Lag1_Perfs` | Encoded performance/preview count 1 week prior |
| `Tony_Flag` | Tony Award for Best Musical nomination indicator (0/1) |
| `Week_Of_Year` | ISO week number (1–53) capturing seasonal timing |

---

## 5. Main Result

Both ML models improve modestly over the previous-week persistence baseline on the held-out 2026 test set (`1,346` observations), with **Random Forest** achieving the lowest error:

| Model | Test Obs | MAE | RMSE | MAE vs. Baseline |
|---|---:|---:|---:|---:|
| Persistence baseline (`Lag1_Gross`) | 1,346 | $138,700.66 | $222,494.50 | — |
| Ridge regression (`alpha=1.0`) | 1,346 | $135,059.24 | $213,084.61 | -2.6% (-$3,641.42) |
| **Random Forest (`n_estimators=300`)** | **1,346** | **$134,058.10** | **$208,153.04** | **-3.3% (-$4,642.56)** |

### Random Forest feature importances

| Feature | Importance |
|---|---:|
| `Lag1_Gross` | 42.8% |
| `Lag2_Gross` | 29.8% |
| `Lag1_Avg_Ticket` | 14.8% |
| `Lag1_Pct_Cap` | 7.2% |
| `Week_Of_Year` | 3.2% |
| `Lag1_Perfs` | 1.3% |
| `Tony_Flag` | 1.0% |

### Visual comparison

![Actual vs. Predicted Broadway Gross](results/actual_vs_predicted.png)

### Interpretation

Broadway weekly box-office gross behaves closely to a random walk: prior-week and two-weeks-prior gross together account for **72.6%** of Random Forest feature importance, and adding ticket pricing, capacity utilization, performance counts, Tony status, and week-of-year yields a real but modest **3.3% reduction in MAE** (and **6.4% reduction in RMSE**). The weekly aggregate plot illustrates why lag-based models struggle most around sharp calendar transitions (such as the post-New Year drop on January 11, 2026, and mid-year holiday shifts), where predictions lag one week behind sudden demand swings.

---

## 6. Error Investigation

Using [`analysis/explor.ipynb`](analysis/explor.ipynb), we examined the largest Random Forest misses across the 1,346 test observations:

- **Full test-set IQR flags:** A within-show IQR rule flags **71 of 1,346 observations (5.3%)** as unusually large errors for that show, spanning **33 of 58** shows active in the 2026 test set.
- **Top 20 largest absolute errors:**
  - **17 of 20** were flagged as unusually large errors relative to that show's own test-period errors; **2 of 20** coincided with statistically unusual actual grosses (`The Book of Mormon` on 2026-06-14 at \$2,238,369 and `Moulin Rouge! The Musical` on 2026-08-23 at \$2,196,205).
  - **Repeated shows:** *Harry Potter and the Cursed Child* (4 times), *The Lion King* (3), *The Book of Mormon* (2), *Just in Time* (2), and *Every Brilliant Thing* (2).
  - **Repeated dates:** `2026-01-11` appeared 4 times (immediately following the New Year holiday week), and `2026-04-05` (Easter/spring break) and `2026-08-23` each appeared twice.

---

## 7. Known Gaps and Limitations

1. **Modest predictive gain over persistence:** A 3.3% MAE improvement suggests that without exogenous predictors, weekly box-office revenue is dominated by recent run momentum rather than week-to-week pricing or capacity differences.
2. **Unobserved event drivers:** The dataset lacks explicit indicators for major U.S. holidays, star casting changes, closing-week announcements, weather/disruptions, and Tony broadcast/win effects — factors that likely drive the 5.3% high-error tail and the large gap between MAE (\$134K) and RMSE (\$208K).
3. **`PerfsPreviews` encoding:** In [`analysis/clean.py`](analysis/clean.py), `Perfs` retains the raw concatenated integer from `PerfsPreviews` (e.g., `80` for 8 regular performances + 0 previews, `44` for 4 performances + 4 previews) rather than separating regular performances and preview counts into distinct features.
4. **Unused partially missing field (`Top Ticket`):** `Top Ticket` has 226 missing values where Playbill reported only an average ticket price, so it is excluded from current models.
5. **Minor scraped string truncation and legacy checkpoint links:** At least one show name is truncated in the scraped data (`"Two Strangers ("`). Additionally, the historical Checkpoint 2 file [`analysis/baseline.ipynb`](analysis/baseline.ipynb) is plain Python code saved with a `.ipynb` extension referencing an earlier header; the current [`analysis/models.py`](analysis/models.py) supersedes it and reproduces the exact same 1,346-row persistence baseline cleanly.
6. **Acquisition script dependency:** [`acquisition/PlaybillScrape.ipynb`](acquisition/PlaybillScrape.ipynb) imports `seaborn`, which is not listed in [`pyproject.toml`](pyproject.toml) because live scraping is not part of the downstream modeling reproduction pipeline (raw and processed CSVs are committed).
