# Feature Engineering Documentation

## 1. Project Overview

**Project:** Demand Forecasting & Inventory Optimization Using Machine Learning  
**Organization:** Qveto Technologies  
**Task:** Feature Engineering  
**Member:** Member 1

The objective of feature engineering is to create useful input variables from historical sales data to help machine learning models forecast future product demand.

## 2. Dataset Information

The cleaned training dataset contains:

- Total records: 3,000,888
- Stores: 54
- Product families: 33
- Unique dates: 1,684
- Start date: 2013-01-01
- End date: 2017-08-15
- Duplicate records: 0

The test dataset contains 28,512 records covering 2017-08-16 to 2017-08-31.

## 3. Features Created

### 3.1 Calendar Features

The following features were extracted from the date column:

- year
- month
- day
- day_of_week
- week_of_year
- quarter
- is_weekend

These features help identify daily, weekly, monthly, and seasonal demand patterns.

### 3.2 Lag Features

Historical sales values were used to create:

- sales_lag_1
- sales_lag_7
- sales_lag_14
- sales_lag_30

These features represent sales from previous calendar dates and help capture historical demand patterns.

### 3.3 Rolling Average Features

Rolling averages were created using historical sales:

- sales_rolling_mean_7
- sales_rolling_mean_14
- sales_rolling_mean_30

The current day's sales are excluded from these calculations to prevent target leakage.

### 3.4 Holiday Features

The following binary features were created:

- is_national_holiday
- is_regional_holiday
- is_local_holiday

These features identify holidays at different geographical levels.

### 3.5 Promotion Feature

The `is_on_promotion` feature was created from the original `onpromotion` column.

It indicates whether a product was on promotion.

### 3.6 Store Information

The following store-related features were included:

- city
- state

These features provide geographical information about stores.

## 4. Missing Value Analysis

Missing values were observed in the lag and rolling features because some historical dates were unavailable.

The missing values were investigated rather than automatically replaced with zero.

Zero was not used as a replacement because missing historical sales information does not necessarily mean that actual sales were zero.

## 5. Feature Validation

The following checks were performed:

- Verified lag values against historical sales.
- Verified 7-day, 14-day, and 30-day rolling averages against manual calculations.
- Checked missing values in the training and test datasets.
- Checked duplicate records.
- Verified training and test date ranges.
- Identified columns that should not be used as model inputs.

All four sample lag checks and all three sample rolling-average checks matched their expected historical calculations.

## 6. Target Leakage Prevention

The target variable is `sales`.

The following columns should not be used as model input features:

- `sales` – target variable.
- `is_zero_sale` – derived from actual sales.
- `id` – record identifier.

For multi-day forecasting, future sales are unavailable. Lag and rolling features for future dates must therefore be generated using an appropriate forecasting strategy, such as recursive forecasting, in coordination with the team.

## 7. Final Dataset Validation

Training dataset:

- Shape: 3,000,888 rows × 27 columns.
- Stores: 54.
- Product families: 33.
- Unique dates: 1,684.
- Duplicate store-family-date records: 0.

Test dataset:

- Shape: 28,512 rows × 5 columns.
- Forecast period: 2017-08-16 to 2017-08-31.
- Missing values: 0.

## 8. Conclusion

Feature engineering was performed on the cleaned historical sales dataset.

Calendar, lag, rolling average, holiday, promotion, and store-related features were created and checked.

The engineered dataset was validated for its structure, date range, missing values, and duplicate records.

The dataset and feature documentation are prepared for the next stages of the team's forecasting and model evaluation workflow.