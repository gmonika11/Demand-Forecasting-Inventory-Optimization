# Dataset Source Notes

## Project
Demand Forecasting & Inventory Optimization Using Machine Learning

## 1. Primary Dataset Source

**Dataset Name:** Store Sales – Time Series Forecasting

**Platform:** Kaggle

**Source URL:** https://www.kaggle.com/competitions/store-sales-time-series-forecasting/data

**Dataset Description:**

This dataset provides historical retail sales information from stores in Ecuador. It also includes store details, holiday and event information, transaction counts, and daily oil prices.

## 2. Collected Files

The following six original CSV files were downloaded and stored in the project's `data/raw/` directory.

| File Name | Description |
|---|---|
| train.csv | Historical sales records |
| test.csv | Records for which sales predictions are required |
| stores.csv | Store location and classification details |
| holidays_events.csv | Holiday and event information |
| transactions.csv | Daily store transaction counts |
| oil.csv | Daily crude oil prices |

## 3. Data Storage

**Folder:** `data/raw/`

All downloaded CSV files are preserved in their original format. No modifications or cleaning have been performed on these original files.

The raw data files are excluded from Git tracking through `.gitignore`. Team members should obtain the dataset from the original Kaggle source, subject to its access and usage terms.

## 4. Dataset Coverage

- Historical sales period: 1 January 2013 to 15 August 2017.
- Number of stores: 54.
- Number of product categories: 33.
- Test data begins: 16 August 2017.

## 5. Known Limitations

1. Actual inventory-on-hand quantities are not provided.
2. Supplier lead times are not available.
3. Replenishment order records are not included.
4. Sales are recorded at store and product-family level, not individual SKU level.
5. The oil dataset contains missing values.
6. Sales recorded during stockouts may not represent actual customer demand.

These limitations should be considered when developing forecasting and inventory optimization methods. Missing business information must not be fabricated.

## 6. Team Usage

- **Member 1:** Dataset collection, repository setup, schema inspection, and documentation.
- **Member 2:** Data quality checks and cleaning.
- **Member 3:** Exploratory Data Analysis (EDA).

All team members should refer to the original dataset source and this documentation when working with the collected data.

---

**Prepared by:** Member 1 – Data Collection & Repository Setup