# Modelling Report

## Customer Segmentation

Customer segmentation was performed using
K-Means clustering on 1048 unique customers.

The following three customer-level features were used:

- orders_last_90d
- avg_order_value_inr
- customer_tenure_days

The variables were standardized before clustering
because they have different numerical scales.

## K-Means Evaluation

|      K |   Inertia |   Silhouette Score |
|-------:|----------:|-------------------:|
| 2.0000 | 1473.6338 |             0.5337 |
| 3.0000 |  465.9061 |             0.7000 |
| 4.0000 |  362.4480 |             0.5825 |
| 5.0000 |  305.3022 |             0.5770 |
| 6.0000 |  260.3569 |             0.4918 |

## Selection of K

The highest silhouette score was achieved at K=3 (0.7000). The estimated inertia elbow was at K=3, with a silhouette score of 0.7000. K=3 was selected by preferring the elbow when its silhouette score is within 0.02 of the best score.

## Segment Profiles

|   segment |   Customer_Count |   Mean_Orders_Last_90d |   Mean_Order_Value |   Mean_Tenure_Days |   Refund_Rate_Pct | Business_Name        |
|----------:|-----------------:|-----------------------:|-------------------:|-------------------:|------------------:|:---------------------|
|         0 |              366 |                  2.221 |            325.948 |             60.986 |            11.407 | Newer Customers      |
|         1 |              412 |                 14.005 |            278.585 |            704.573 |             9.904 | Frequent Customers   |
|         2 |              270 |                  5.122 |            740.004 |            510.993 |            12.778 | High-Spend Customers |

Customer characteristics are averaged at the customer
level. Refund rates are calculated at the order level
within each segment.

The fitted scaler and K-Means model are saved in
models/segmenter.pkl.
