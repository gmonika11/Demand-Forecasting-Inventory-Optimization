# Week 2 baseline forecast evaluation

## What was evaluated

I compared two simple forecasts using the cleaned daily sales history from Week 1. A series is one store and one product family. The evaluation covers 54 stores and 33 families, giving 1,782 series. The target is recorded sales on the source scale. The files do not define a common physical unit across families.

## Evaluation setup

The repository did not yet contain a Member 2 split plan or baseline implementation when this evaluation was prepared. I used the following provisional windows. Confirm them with Member 2 before combining the Week 2 results.

| Window | Dates | Use |
| --- | --- | --- |
| Initial training | 1 Jan 2013 to 14 Jul 2017 | Historical observations |
| Validation | 15 Jul to 30 Jul 2017 | Compare baselines over 16 days |
| Test | 31 Jul to 15 Aug 2017 | Final internal holdout over 16 days |

For validation, each forecast uses only observations before 15 July. For the test, the history is expanded through 30 July. Both models forecast the entire 16-day window at once. The separate competition test file has no actual sales and is excluded from scoring.

The naive model repeats the latest observed sale for each series. The seasonal naive model repeats the most recent observed sale for the matching weekday. If that weekday is missing, it uses an older observation of the same weekday. A series with no suitable history remains unscored. Missing calendar dates are never treated as zero. Recorded zeros remain in the evaluation.

## Results

| Split | Model | Observations | MAE | RMSE |
| --- | --- | ---: | ---: | ---: |
| Validation | Naive | 28,512 | 128.13 | 473.95 |
| Validation | Seasonal naive (7 days) | 28,512 | 67.29 | 266.72 |
| Test | Naive | 28,512 | 207.51 | 725.69 |
| Test | Seasonal naive (7 days) | 28,512 | 96.54 | 348.38 |

MAE is the mean absolute difference between predicted and actual sales. RMSE is the square root of the mean squared difference and gives larger errors more weight. Both metrics pool the individual store-family-day errors. Each scored observation has equal weight. The CSV also gives metrics separately for each store-family series.

Seasonal naive reduced validation MAE by 47.5% and test MAE by 53.5% relative to naive. On the test window, it had lower MAE for 1,082 series, higher MAE for 525 and tied for 175. A weekly reference is a useful baseline for this period. The result does not establish that it will win for every series or future period.

## Reading the graphs

The actual versus predicted plots sum the scored series for each day. These totals show changes on the source scale and can hide errors that cancel across stores or families. Use the per-series CSV to investigate individual errors. The comparison chart shows pooled MAE and RMSE for each holdout.

## Limitations

The source contains recorded sales, which may understate demand during stockouts. Inventory and availability records are absent, so stockouts cannot be confirmed. The evaluation retains observed zero sales and makes no lost-demand adjustment. Missing dates are not scored. The 16-day horizon and 7-day season are explicit choices pending the team's split plan. Results may change with different windows or a rolling-origin evaluation.

## Reproduce

Place Week 1's cleaned history at `data/interim/train_clean.csv.gz` in the repository. Run `python src/baseline_evaluation.py` from the project root, or open `notebooks/04_baseline_evaluation.ipynb`. The script writes the per-series evaluation, pooled summary, daily comparison and figures under `reports/`. Run tests with `python -m unittest discover -s tests -v`.
