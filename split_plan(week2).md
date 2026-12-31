# Data Splitting Plan

## 1. Dataset Overview

- Dataset: Daily Store-Item Sales
- Total records: 913,000
- Number of stores: 10
- Number of products: 50
- Total store-item time series: 500
- Date range: 2013-01-01 to 2017-12-31

## 2. Forecast Horizons

The project uses three forecast horizons:

- 7 days
- 14 days
- 30 days

## 3. Chronological Data Splitting

The dataset is divided chronologically to prevent data leakage.

| Dataset | Start Date | End Date | Records |
|---|---|---|---:|
| Training | 2013-01-01 | 2016-12-31 | 730,500 |
| Validation | 2017-01-01 | 2017-06-30 | 90,500 |
| Testing | 2017-07-01 | 2017-12-31 | 92,000 |

## 4. Aggregation Strategy

Sales are organized by:

- Date
- Store
- Item

This creates 500 daily store-item time series.

The dataset does not contain a product-family column. Therefore, forecasting is performed at the store-item level.

## 5. Baseline Forecasting Methods

### Naive Forecasting
Uses the most recent observed sales value to predict future sales.

### Seasonal Naive Forecasting
Uses the sales value from the same weekday in the previous week, with a seasonal period of 7 days.

## 6. Evaluation Metrics

- MAE: Mean Absolute Error
- RMSE: Root Mean Squared Error
- WAPE: Weighted Absolute Percentage Error

## 7. Data Limitations

- No missing dates were found in the store-item time series.
- Inventory levels are not available.
- Stockout periods cannot be identified from the available data.
- Observed sales may underestimate actual demand during stockouts.

## 8. Baseline Results

Seasonal Naive Forecasting performed better than basic Naive Forecasting across all three forecast horizons.

The WAPE improvement was approximately 31–32%.

## 9. Conclusion

A chronological split was used to maintain the time order of the data and avoid data leakage. Seasonal Naive Forecasting was selected as the better-performing baseline model for further comparison.
