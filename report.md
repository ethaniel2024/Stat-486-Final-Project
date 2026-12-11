# Final Project Report: Broadway Box Office Forecasting

**Team:** Scott, Monte, and Ethan  
**Course:** BYU STAT 486 (Fall 2026)  
**Route:** C (Build a Dataset and Develop an ML Pipeline)  
**Setup and Run Instructions:** See [README.md](README.md) and [05-reproduction-draft.md](05-reproduction-draft.md)

## Question and motivation

Our team chose Route C: buildin a dataset and using it in a machine-learning pipeline. We wanted to see if historical weekly data about Broadway shows can predict each show's gross revenue for the following week. We chose this project because we are interested in Broadway and wanted experience taking self-collected data through cleaning, modeling, and evaluation.

## Data and context

We collected weekly Broadway box-office data from [Playbill Grosses](https://playbill.com/grosses) using our custom web-scraping script, [`acquisition/PlaybillScrape.ipynb`](acquisition/PlaybillScrape.ipynb), and added stuff like Tony Award for Best Musical nomination status from [Wikipedia](https://en.wikipedia.org/wiki/Tony_Award_for_Best_Musical). Each row represents one Broadway show during one reporting week from January 2, 2022 to November 1, 2026. The Playbill Grosses page credits The Broadway League as the data provider.

The raw scraped dataset ([`data/raw/Uncleaned_Broadway_Data.csv`](data/raw/Uncleaned_Broadway_Data.csv)) and initial processed table ([`data/processed/Broadway_Data.csv`](data/processed/Broadway_Data.csv)) contained 7,371 observations across 207 shows and 253 weeks. During cleaning in [`analysis/clean.py`](analysis/clean.py), we removed 24 rows missing a show name or theater, leaving 7,347 rows in [`data/processed/Broadway_Data_Clean.csv`](data/processed/Broadway_Data_Clean.csv). Cleaning also separated fields that had run together in the HTML tables, including average and top ticket prices and seats sold and theater capacity. The cleaned dataset had no missing reporting weks and no duplicate show-week rows. It still has 226 missing values in `Top Ticket` where Playbill only listed an average price, so we excluded `Top Ticket` as a predictor.

The data were publicly visible on Playbill, and we committed the collected CSVs in our project repository so the pipeline can be reproduced for grading. However, we have not confirmed whether the source's terms permit automated collection or broader public redistribution. Public availability and educational use do not by themselves establish permission.

## Project path and ML approach

We built the pipeline in four stages: data acquisition ([`acquisition/PlaybillScrape.ipynb`](acquisition/PlaybillScrape.ipynb)), data cleaning ([`analysis/clean.py`](analysis/clean.py)), feature engineering and modeling ([`analysis/models.py`](analysis/models.py)), and error analysis ([`analysis/explor.ipynb`](analysis/explor.ipynb)). Using the cleaned dataset, we trained models on pre-2026 data (5,778 show-weeks) and tested them on 1,346 show-weeks from January 4 to November 1, 2026.

We compared a peristence baseline (which predicts a show's gross using its gross from the previous week) with Ridge regression and a 300-tree Random Forest (`max_features="sqrt"`). Both ML models used seven features: prior-week gross (`Lag1_Gross`), two-weeks-prior gross (`Lag2_Gross`), prior-week average ticket price (`Lag1_Avg_Ticket`), prior-week capacity percentage (`Lag1_Pct_Cap`), prior-week performance count (`Lag1_Perfs`), Tony nomination flag (`Tony_Flag`), and ISO week of year (`Week_Of_Year`).

We wrote our acquisiton, cleaning, modeling, and error-analysis code ourselves using standard Python libraries (`pandas`, `numpy`, `scikit-learn`, and `matplotlib`), with AI assistance for checking code, fixing bugs, and writing parts of the error-investigation notebook.

## Challenges and responses

Our main data challenge was that several scraped columns were concatenated strings, such as `"$129.33$249.00"` for average and top ticket prices and `"9,5081,727"` for seats sold and theater capacity. Removing commas before splitting initially mis-parsed some 8-digit seat strings. We fixed this in [`analysis/clean.py`](analysis/clean.py) by matching comma-grouped numbers before removing commas, which produced realistic theater capacities (575 to 1,926 seats) acrosz all rows.

We also hit a cross-machine reproducibility issue during checkpoint review: `RandomForestRegressor` with `n_jobs=-1` and unpinned Python versions produced slightly different errors across machines. We fixed this by adding [`.python-version`](.python-version) (`3.13`), locking dependencies with [`pyproject.toml`](pyproject.toml) and [`uv.lock`](uv.lock), setting `n_jobs=1` in [`analysis/models.py`](analysis/models.py), and computing optional-feature imputation medians strictly on the training set.

## Decisions and reasoning

We included Ridge regression to test whether a linear combination of lagged features improves on last week's gross, and Random Forest to test whether nonlinear interactions (such as pricing, capacity, and week of year) add further signal. We kept Random Forest as our main model because it achieved the lowest MAE and RMSE on the 2026 test set.

We dropped the 24 rows missing show or theater identifiers (0.3% of the data) and excluded `Top Ticket` rather than dropping or imputing 226 rows. Because the Random Forest improvement over the baseline was modest, we decided to spend our later effort inspecting the largest prediction errors in [`analysis/explor.ipynb`](analysis/explor.ipynb) rather than tuning more complex models.

## Evaluation

We evaluated all models on the same 1,346 held-out observations from January 4 to November 1, 2026, using a rolling one-week-ahead forecast. We used Mean Absolute Error (MAE) as our primary metric because it measures typical prediction error in dollars, and Root Mean Squared Error (RMSE) as a secondary metric because it penalizes large misses more heavily. The persistence baseline (`Lag1_Gross`) gives a direct benchmark for whether additional predictors and ML complexity add value.

To prevent data leakage, all historical predictors are lagged by show, and rows are included only if the previous observation occurred exactly 7 days earlier (`Days_Between == 7`). `StandardScaler` and training medians for optional lagged features are fit only on pre-2026 training data. As noted below, the one remaining leakage risk is `Tony_Flag`, which does not filter nominations by announcement date.

## Results and supporting evidence

| Model | Test obs | MAE | RMSE | MAE vs. Baseline |
|---|---:|---:|---:|---:|
| Persistence baseline | 1,346 | $138,700.66 | $222,494.50 | - |
| Ridge regression | 1,346 | $135,059.24 | $213,084.61 | -2.6% |
| **Random Forest** | **1,346** | **$134,058.10** | **$208,153.04** | **-3.3%** |

Full numerical outputs and feature importances are saved in [`results/model_results.md`](results/model_results.md) and [`results/model_predictions.csv`](results/model_predictions.csv). Random Forest reduced MAE by $4,642.56 (3.3%) and RMSE by $14,341.46 (6.4%) relative to the baseline. `Lag1_Gross` (42.8%) and `Lag2_Gross` (29.8%) together accounted for 72.6% of Random Forest feature importance, followed by `Lag1_Avg_Ticket` (14.8%) and `Lag1_Pct_Cap` (7.2%). Feature importance shows what the model relied on, not causal effects or each feature's standalone contribution.

![Actual vs. Predicted Broadway Weekly Gross](results/actual_vs_predicted.png)

In [`results/actual_vs_predicted.png`](results/actual_vs_predicted.png), predictions cluster around the diagonal on steady weeks but lag behind sharp turning points such as the post-New Year drop on January 11, 2026. Error analysis in [`analysis/explor.ipynb`](analysis/explor.ipynb) flagged 71 of 1,346 test weeks (5.3%) as unusually large within-show IQR errors across 33 of 58 shows. Among the 20 largest misses, 17 were unusual for that show, only 3 had predictions outside that show's pre-2026 range, and 4 occurred on `2026-01-11` immediately following the holiday peak.

## Route-specific evidence

Following Route C, we collected and combined Playbill grosses with Tony nomination data, cleaned concatenated strings, verified zero duplicate show-weeks and zero missing reporting weeks across 253 weeks, and fed the resulting 7,347-row dataset into a reproducible ML pipeline. Quality checks showed clean numeric ranges after fixing seat splitting and confirmed that only `Top Ticket` retained missing values (226 rows), which we excluded.

The modeling results show that the cleaned historical dataset supports stable one-week-ahead forecasting and yields a modest 3.3% MAE improvement over persistence. At the same time, the large gap between MAE ($134,058.10) and RMSE ($208,153.04) shows that lagged box-office data alone cannot anticipate abrupt weekly swings.

## Interpretation and limitations

Our models predict weekly gross revenue in dollars, not ticket prices or whether revenue will move up or down, so they cannot be used to spot cheap tickets or reliably classify direction. The results indicate that Broadway weekly revenue behaves closely to a random walk, where last week's gross carries most of the signal.

Three dataset limtations remain. First, `PerfsPreviews` is still stored as a single combined integer in `Perfs` rather than separate performance and preview counts, and one scraped show name is truncated (`"Two Strangers ("`). Second, the dataset lacks event indicators such as holidays, cast changes, or closing announcements, which likely drive the largest misses. Third, `Tony_Flag` marks whether a show was ever nominated for Best Musical rather than when the nomination occurred, which could introduce mild look-ahead leakage, though `Tony_Flag` accounted for only 1.0% of Random Forest feature importance.

## Learning and next steps

This project showed us that clean data engineering and strict leakage checks matter just as much as model choice, and that extra features only help modestly when a series is dominated by week-to-week momentum. A clear next step is to add calendar holiday indicators, split `PerfsPreviews` into separate columns, fiter `Tony_Flag` by nomination date, and test whether scheduled performance counts for the target week reduce misses around holiday shifts.

## Contributions and credits

We all worked together for the main parts of the project, but we each took the lead on some specific areas:

- **Ethan:** Built [`acquisition/PlaybillScrape.ipynb`](acquisition/PlaybillScrape.ipynb) (Playbill and Wikipedia scraping) and the initial persistence baseline ([`analysis/baseline.ipynb`](analysis/baseline.ipynb)), completed the data checkpoint, and prepared project slides.
- **Monte:** Built [`analysis/clean.py`](analysis/clean.py) and [`analysis/models.py`](analysis/models.py), set up the `uv` environment ([`pyproject.toml`](pyproject.toml), [`.python-version`](.python-version)) and determinism fixes, and completed the working investigation and reproduction draft checkpoints.
- **Scott:** Added reporting-week gap checks to [`analysis/clean.py`](analysis/clean.py), built the error-investigation notebook ([`analysis/explor.ipynb`](analysis/explor.ipynb)), locked dependencies in [`uv.lock`](uv.lock), and drafted the final report.

**AI disclosure:** AI tools were used to check code, debug splitting, assist with writing parts of the analysis and error-investigation code.

**Sources and setup:**
- Data sources: [Playbill Grosses](https://playbill.com/grosses) (credited to The Broadway League) and [Wikipedia: Tony Award for Best Musical](https://en.wikipedia.org/wiki/Tony_Award_for_Best_Musical).
- Libraries: [pandas](https://pandas.pydata.org/), [NumPy](https://numpy.org/), [scikit-learn](https://scikit-learn.org/), and [Matplotlib](https://matplotlib.org/).
- Setup and exact run commands: See [README.md](README.md).
