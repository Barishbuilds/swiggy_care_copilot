# Data Audit Report

## Environment

- Python: 3.12.8
- NumPy: 2.5.5
- Pandas: 3.1.2

## Raw Dataset Overview

- Total rows: 4080
- Total columns: 21
- Duplicate rows: 80

## Column Types and Missing Values

|                      | Data Type   |   Missing Values |
|:---------------------|:------------|-----------------:|
| order_id             | str         |                0 |
| customer_id          | str         |                0 |
| order_date           | str         |                0 |
| order_hour           | int64       |                0 |
| city                 | str         |                0 |
| city_tier            | str         |                0 |
| cuisine_category     | str         |                0 |
| membership_level     | str         |                0 |
| payment_mode         | str         |                0 |
| weather              | str         |                0 |
| items_count          | int64       |                0 |
| order_value_inr      | int64       |                0 |
| delivery_distance_km | float64     |                0 |
| promised_eta_min     | int64       |                0 |
| actual_delivery_min  | int64       |                0 |
| restaurant_rating    | float64     |              169 |
| customer_age         | float64     |              195 |
| customer_tenure_days | int64       |                0 |
| orders_last_90d      | int64       |                0 |
| avg_order_value_inr  | int64       |                0 |
| refund_requested     | int64       |                0 |

## Numerical Summary

|                      |     count |     mean |      std |      min |      25% |      50% |      75% |       max |
|:---------------------|----------:|---------:|---------:|---------:|---------:|---------:|---------:|----------:|
| order_hour           | 4080.0000 |  17.2833 |   3.7804 |  10.0000 |  14.0000 |  18.0000 |  20.0000 |   23.0000 |
| items_count          | 4080.0000 |   3.5892 |   1.5836 |   1.0000 |   2.0000 |   3.0000 |   5.0000 |    9.0000 |
| order_value_inr      | 4080.0000 | 397.3439 | 370.3997 |  95.0000 | 244.7500 | 312.0000 | 430.0000 | 8874.0000 |
| delivery_distance_km | 4080.0000 |   4.1320 |   2.3687 |   0.4000 |   2.4000 |   3.7000 |   5.4000 |   14.0000 |
| promised_eta_min     | 4080.0000 |  36.5123 |   9.9172 |  15.0000 |  29.0000 |  35.0000 |  42.0000 |   80.0000 |
| actual_delivery_min  | 4080.0000 |  50.9583 |  18.8397 |  13.0000 |  39.0000 |  49.0000 |  59.0000 |  290.0000 |
| restaurant_rating    | 3911.0000 |   4.0840 |   0.4919 |   2.5000 |   3.7000 |   4.1000 |   4.4000 |    5.0000 |
| customer_age         | 3885.0000 |  40.7977 |  13.8887 |  18.0000 |  28.0000 |  41.0000 |  53.0000 |   65.0000 |
| customer_tenure_days | 4080.0000 | 557.5735 | 293.4215 |   3.0000 | 417.7500 | 588.0000 | 755.0000 | 1309.0000 |
| orders_last_90d      | 4080.0000 |  10.9130 |   5.7751 |   1.0000 |   5.0000 |  13.0000 |  15.0000 |   22.0000 |
| avg_order_value_inr  | 4080.0000 | 370.7203 | 184.1743 | 156.0000 | 262.0000 | 298.5000 | 355.0000 |  963.0000 |
| refund_requested     | 4080.0000 |   0.1069 |   0.3090 |   0.0000 |   0.0000 |   0.0000 |   0.0000 |    1.0000 |

## Data Cleaning Decisions

### Duplicate Removal

Removed 80 exact duplicate rows,
preserving the first occurrence of each observation.

### Date Conversion

Converted order_date into a datetime column using
the explicit format %d-%m-%Y.

### Missing Value Treatment

| Column | Imputation Statistic | Value |
|---|---|---:|
| restaurant_rating | Median | 4.1 |
| customer_age | Median | 41.0 |

The median restaurant rating represents a typical
rating and is relatively resistant to unusually low
or high observations.

The median customer age represents the central age
of customers without being strongly influenced
by extreme observations.

### Outlier Treatment

- Q1: 245.0
- Q3: 429.0
- IQR: 184.0
- Lower fence: -31.0
- Upper fence: 705.0
- Flagged orders: 410

The 1.5 x IQR rule was used to identify unusual
order values.

Deleting these observations could remove legitimate
high-value transactions and potentially useful
information for refund-risk prediction.

Therefore, all orders were retained and flagged using
the boolean column is_high_value_order.

## Cleaned Dataset Summary

- Total rows: 4000
- Total columns: 22
- Missing values: 0
- Duplicate order IDs: 0

## Feature Engineering Decisions

### Distance Binning

Bin edges: 0, 3, 6, 10 and positive infinity.

Labels: Short, Medium, Long and Very Long.

The intervals are right-inclusive, with the lowest
boundary included.

### Membership Encoding

- Basic = 0
- Silver = 1
- Gold = 2

Alphabetical encoding would assign Gold a smaller
numerical value than Silver.
This would incorrectly represent the membership hierarchy.

### Feature Scaling

Feature scaling is not performed during feature engineering.

During model training, scaling will be fitted only on
the training data and applied to the test data using
the fitted transformation to prevent test-set leakage.

A known simplification of the assignment is that
cleaning and customer segmentation statistics are
computed using all observations by design.

In production machine learning, data-dependent
preprocessing would normally be fitted using training
data only.
