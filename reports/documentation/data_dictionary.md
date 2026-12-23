# Data Dictionary
## Project: Demand Forecasting & Inventory Optimization Using Machine Learning

**Dataset Source:** [Kaggle – Store Sales: Time Series Forecasting](https://www.kaggle.com/competitions/store-sales-time-series-forecasting/data)

This document describes the datasets collected for the project, including their columns, meanings, and data types.

---

## 1. train.csv – Historical Sales Data

**Rows:** 3,000,888  
**Columns:** 6

| Column | Data Type | Description |
|---|---|---|
| id | int64 | Unique identifier for each sales record. |
| date | object | Date of the sales record. |
| store_nbr | int64 | Unique store number. |
| family | object | Product category. |
| sales | float64 | Sales quantity for the product category at a store on a particular date. |
| onpromotion | int64 | Number of items on promotion. |

**Purpose:** Contains historical sales records used for demand forecasting.

## 2. test.csv – Forecasting Input Data

**Rows:** 28,512  
**Columns:** 5

| Column | Data Type | Description |
|---|---|---|
| id | int64 | Unique identifier for each test record. |
| date | object | Date for which sales must be forecast. |
| store_nbr | int64 | Store number. |
| family | object | Product category. |
| onpromotion | int64 | Number of items on promotion. |

**Purpose:** Contains future records for which the forecasting model will generate sales predictions. Actual sales values are not provided.

## 3. stores.csv – Store Information

**Rows:** 54  
**Columns:** 5

| Column | Data Type | Description |
|---|---|---|
| store_nbr | int64 | Unique store number. |
| city | object | City where the store is located. |
| state | object | State where the store is located. |
| type | object | Store type. |
| cluster | int64 | Cluster group assigned to the store. |

**Purpose:** Provides information about store locations and store characteristics.

## 4. holidays_events.csv – Holidays and Events

**Rows:** 350  
**Columns:** 6

| Column | Data Type | Description |
|---|---|---|
| date | object | Date of the holiday or event. |
| type | object | Type of holiday or event. |
| locale | object | Geographic level of the event, such as local, regional, or national. |
| locale_name | object | Name of the city, region, or country associated with the event. |
| description | object | Description of the holiday or event. |
| transferred | bool | Indicates whether the holiday was transferred to another date. |

**Purpose:** Provides calendar information that may help identify holiday-related demand patterns.

## 5. transactions.csv – Store Transactions

**Rows:** 83,488  
**Columns:** 3

| Column | Data Type | Description |
|---|---|---|
| date | object | Date of the transaction record. |
| store_nbr | int64 | Store number. |
| transactions | int64 | Number of transactions recorded at the store on that date. |

**Purpose:** Provides information about daily customer transaction activity at each store.

## 6. oil.csv – Daily Oil Prices

**Rows:** 1,218  
**Columns:** 2

| Column | Data Type | Description |
|---|---|---|
| date | object | Date of the oil price record. |
| dcoilwtico | float64 | Daily West Texas Intermediate (WTI) crude oil price. |

**Purpose:** Provides daily oil price information that may be useful as an external economic feature.

---

## General Dataset Observations

1. The historical sales dataset covers 1 January 2013 to 15 August 2017.
2. The sales data includes 54 stores and 33 product categories.
3. The test dataset contains records beginning 16 August 2017.
4. Date columns are currently stored as object (text) data types.
5. The oil dataset contains missing values.
6. The test dataset does not contain actual sales values.

## Important Project Limitations

- These datasets do not provide actual inventory-on-hand quantities.
- Supplier lead times and replenishment order information are not included.
- Sales are aggregated by store and product family rather than individual product SKU.
- Missing values and data quality issues must be investigated during the cleaning stage.

**Prepared by:** Member 1 – Data Collection & Repository Setup