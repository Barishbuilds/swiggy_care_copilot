# Exploratory Data Analysis

The analysis uses the raw orders dataset containing
4080 rows and 21 columns.

## 1. Five-Number Summary

|                      |   Minimum |       Q1 |   Median |       Q3 |   Maximum |   Skewness |
|:---------------------|----------:|---------:|---------:|---------:|----------:|-----------:|
| order_value_inr      |   95.0000 | 244.7500 | 312.0000 | 430.0000 | 8874.0000 |    12.3420 |
| delivery_distance_km |    0.4000 |   2.4000 |   3.7000 |   5.4000 |   14.0000 |     1.0593 |
| actual_delivery_min  |   13.0000 |  39.0000 |  49.0000 |  59.0000 |  290.0000 |     2.6294 |
| restaurant_rating    |    2.5000 |   3.7000 |   4.1000 |   4.4000 |    5.0000 |    -0.1385 |

The most skewed variable is order_value_inr.
A small number of very expensive orders create
a long right tail in its distribution.

## 2. IQR Outlier Analysis

| Feature              |       Q1 |       Q3 |      IQR |   Lower Fence |   Upper Fence |   Outlier Count |
|:---------------------|---------:|---------:|---------:|--------------:|--------------:|----------------:|
| order_value_inr      | 244.7500 | 430.0000 | 185.2500 |      -33.1250 |      707.8750 |             421 |
| delivery_distance_km |   2.4000 |   5.4000 |   3.0000 |       -2.1000 |        9.9000 |             106 |
| actual_delivery_min  |  39.0000 |  59.0000 |  20.0000 |        9.0000 |       89.0000 |             108 |
| restaurant_rating    |   3.7000 |   4.4000 |   0.7000 |        2.6500 |        5.4500 |              13 |

Outliers are identified using the 1.5 x IQR rule.
No observations have been removed.

## 3. Correlation with Refund Requests

|                      |   Correlation |
|:---------------------|--------------:|
| refund_requested     |        1.0000 |
| actual_delivery_min  |        0.3343 |
| restaurant_rating    |       -0.1204 |
| order_hour           |        0.0769 |
| items_count          |        0.0512 |
| orders_last_90d      |       -0.0337 |
| avg_order_value_inr  |        0.0334 |
| delivery_distance_km |        0.0197 |
| promised_eta_min     |        0.0170 |
| customer_tenure_days |       -0.0154 |
| customer_age         |       -0.0062 |
| order_value_inr      |        0.0004 |

Actual delivery time has the strongest positive
non-target correlation, while restaurant rating
has the strongest negative correlation.

The target self-correlation is included for reference.
Correlation does not imply causation.

## 4. Group-Wise Refund Rates

### By City Tier

| city_tier   |   Total_Orders |   Refund_Requests |   Refund_Rate |
|:------------|---------------:|------------------:|--------------:|
| Tier-2      |        838.000 |           110.000 |        13.126 |
| Metro       |       3242.000 |           326.000 |        10.056 |

### By Payment Mode

| payment_mode     |   Total_Orders |   Refund_Requests |   Refund_Rate |
|:-----------------|---------------:|------------------:|--------------:|
| Cash on Delivery |        696.000 |            84.000 |        12.069 |
| Wallet           |        418.000 |            48.000 |        11.483 |
| Card             |        758.000 |            83.000 |        10.950 |
| UPI              |       2208.000 |           221.000 |        10.009 |

### By Weather

| weather   |   Total_Orders |   Refund_Requests |   Refund_Rate |
|:----------|---------------:|------------------:|--------------:|
| Rain      |        781.000 |           113.000 |        14.469 |
| Clear     |       3299.000 |           323.000 |         9.791 |

Tier-2 cities, Cash on Delivery and rainy weather
have the highest observed refund rates within
their respective groups.
