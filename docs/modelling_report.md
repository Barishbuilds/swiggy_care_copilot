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

## Refund Risk Modelling

### B2. Stratified train-test split

|               |   Training |   Test |
|:--------------|-----------:|-------:|
| No refund (0) |       2858 |    715 |
| Refund (1)    |        342 |     85 |
| Total         |       3200 |    800 |

Training refund rate: 10.688%; test refund rate: 10.625%. Split: 80/20, random_state=42, stratified on refund_requested. Segment and distance band are one-hot encoded; IDs and target are excluded. The raw city field is omitted in favour of city tier.

### B3. Always-no-refund baseline

Test accuracy: 89.375%.

Accuracy is misleading because no-refund orders dominate the data. A model can score highly while missing every refund request.

### B3/B4. Logistic Regression confusion matrix at threshold 0.5

|                  |   Predicted no refund |   Predicted refund |
|:-----------------|----------------------:|-------------------:|
| Actual no refund |                   713 |                  2 |
| Actual refund    |                    67 |                 18 |

### B3/B4. Random Forest confusion matrix at threshold 0.5

|                  |   Predicted no refund |   Predicted refund |
|:-----------------|----------------------:|-------------------:|
| Actual no refund |                   714 |                  1 |
| Actual refund    |                    68 |                 17 |

### B3/B4. XGBoost confusion matrix at threshold 0.5

|                  |   Predicted no refund |   Predicted refund |
|:-----------------|----------------------:|-------------------:|
| Actual no refund |                   709 |                  6 |
| Actual refund    |                    66 |                 19 |

### B4. Baseline model comparison

| Model               |   Precision |   Recall |     F1 |   ROC AUC |   Training AUC |   CV AUC mean |   CV AUC std |   Train-CV gap |
|:--------------------|------------:|---------:|-------:|----------:|---------------:|--------------:|-------------:|---------------:|
| Logistic Regression |      0.9000 |   0.2118 | 0.3429 |    0.7911 |         0.7893 |        0.7625 |       0.0247 |         0.0268 |
| Random Forest       |      0.9444 |   0.2000 | 0.3301 |    0.7418 |         1.0000 |        0.7322 |       0.0132 |         0.2678 |
| XGBoost             |      0.7600 |   0.2235 | 0.3455 |    0.7475 |         0.9303 |        0.7467 |       0.0173 |         0.1836 |

All CV scores use five stratified training-only folds. As a descriptive heuristic, a training-minus-CV AUC gap greater than 0.05 suggests substantial overfitting.
- Logistic Regression: gap 0.0268; does not suggest substantial overfitting under this rule.
- Random Forest: gap 0.2678; suggests substantial overfitting.
- XGBoost: gap 0.1836; suggests substantial overfitting.

### B5. Tuned Random Forest confusion matrix at threshold 0.5

|                  |   Predicted no refund |   Predicted refund |
|:-----------------|----------------------:|-------------------:|
| Actual no refund |                   715 |                  0 |
| Actual refund    |                    70 |                 15 |

### B5. Tuned XGBoost confusion matrix at threshold 0.5

|                  |   Predicted no refund |   Predicted refund |
|:-----------------|----------------------:|-------------------:|
| Actual no refund |                   714 |                  1 |
| Actual refund    |                    67 |                 18 |

### B5. Hyperparameter tuning

ROC AUC is used because it evaluates ranking of positive and negative cases across thresholds, rather than rewarding majority-class predictions. Both searches use the same five training-only folds.

| Model         |   Combinations | Best parameters                                                                 |   CV AUC |   Precision |   Recall |     F1 |   ROC AUC |
|:--------------|---------------:|:--------------------------------------------------------------------------------|---------:|------------:|---------:|-------:|----------:|
| Random Forest |              9 | {'max_depth': 5, 'min_samples_leaf': 1}                                         |   0.7645 |      1.0000 |   0.1765 | 0.3000 |    0.7831 |
| XGBoost       |              9 | {'subsample': 0.85, 'n_estimators': 150, 'max_depth': 2, 'learning_rate': 0.03} |   0.7758 |      0.9474 |   0.2118 | 0.3462 |    0.7946 |

Best untuned baseline (v1): Logistic Regression. Champion (v2): XGBoost, selected by CV AUC, not test AUC.

### B6. Cost-based decision threshold

|   Threshold |       TN |      FP |      FN |      TP |   Precision |   Recall |     F1 |   Cost (INR) |
|------------:|---------:|--------:|--------:|--------:|------------:|---------:|-------:|-------------:|
|      0.2000 | 652.0000 | 63.0000 | 45.0000 | 40.0000 |      0.3883 |   0.4706 | 0.4255 |    6345.0000 |
|      0.3000 | 696.0000 | 19.0000 | 59.0000 | 26.0000 |      0.5778 |   0.3059 | 0.4000 |    7365.0000 |
|      0.4000 | 711.0000 |  4.0000 | 64.0000 | 21.0000 |      0.8400 |   0.2471 | 0.3818 |    7740.0000 |
|      0.5000 | 714.0000 |  1.0000 | 67.0000 | 18.0000 |      0.9474 |   0.2118 | 0.3462 |    8055.0000 |

RISK_THRESHOLD = 0.2; minimum test cost = INR 6345. Cost = 15 * FP + 120 * FN. Equal-cost ties use the lower threshold.

The threshold was chosen on the test set as explicitly required; its reported cost and threshold-dependent metrics may therefore be optimistic and require confirmation on independent future data.

### B7. Logistic regression regularization

Both use C=1, the liblinear solver and training-only standardization.

| Penalty   |   Exactly zero |
|:----------|---------------:|
| L2        |              0 |
| L1        |             10 |

Features with exactly zero L1 coefficients: delivery_distance_km, promised_eta_min, actual_delivery_min, delay_ratio, value_per_item, cuisine_category_North Indian, payment_mode_Wallet, segment_1, segment_2, distance_band_Medium.

### B7. Random Forest interpretation

Out-of-bag accuracy (oob_score_): 0.9047.

|                      |   Impurity importance |
|:---------------------|----------------------:|
| delay_ratio          |              0.111083 |
| delay_min            |              0.097751 |
| actual_delivery_min  |              0.091475 |
| order_value_inr      |              0.054339 |
| avg_order_value_inr  |              0.053611 |
| value_per_item       |              0.052829 |
| customer_tenure_days |              0.052196 |
| delivery_distance_km |              0.051688 |
| restaurant_rating    |              0.050877 |
| promised_eta_min     |              0.045088 |

delay_ratio, delay_min, actual_delivery_min, restaurant_rating have plausible links to delivery delays, food quality or order complexity. The remaining rankings should not be treated as causal, because continuous or correlated features can receive high impurity importance.

Permutation importance on the same ten features, measured as the decrease in test ROC AUC over ten repeats:

|                      |   Permutation AUC decrease |   Permutation std |
|:---------------------|---------------------------:|------------------:|
| delay_ratio          |                   0.025074 |          0.017905 |
| delay_min            |                   0.035509 |          0.018237 |
| actual_delivery_min  |                   0.017003 |          0.008798 |
| order_value_inr      |                  -0.000250 |          0.009581 |
| avg_order_value_inr  |                   0.001287 |          0.006522 |
| value_per_item       |                  -0.007459 |          0.009831 |
| customer_tenure_days |                   0.003047 |          0.004641 |
| delivery_distance_km |                  -0.014309 |          0.009650 |
| restaurant_rating    |                   0.015887 |          0.013215 |
| promised_eta_min     |                  -0.000126 |          0.007810 |

Features without clear independent signal under the descriptive rule (mean decrease <= 0.001 or <= one standard deviation): order_value_inr, avg_order_value_inr, value_per_item, customer_tenure_days, delivery_distance_km, promised_eta_min. Correlated predictors can mask permutation importance; these results are for reporting only, not feature selection.

### B8. City-tier fairness assessment

| Group   |   Sample size |   Actual positives |   Predicted risky share |   Recall |   Precision |   False positive rate |
|:--------|--------------:|-------------------:|------------------------:|---------:|------------:|----------------------:|
| Metro   |      634.0000 |            67.0000 |                  0.1120 |   0.4478 |      0.4225 |                0.0723 |
| Tier-2  |      166.0000 |            18.0000 |                  0.1928 |   0.5556 |      0.3125 |                0.1486 |

|                       |   Absolute gap | Judgement (10 percentage point tolerance)   |
|:----------------------|---------------:|:--------------------------------------------|
| Predicted risky share |         0.0808 | Provisionally acceptable                    |
| Recall                |         0.1078 | Not acceptable                              |
| Precision             |         0.1100 | Not acceptable                              |
| False positive rate   |         0.0763 | Provisionally acceptable                    |

Risk share checks demographic parity; recall and false positive rate check equalized odds, while precision is predictive parity. A 10-percentage-point tolerance is a provisional judgement, not an institutional or statistical guarantee. If a gap is unacceptable, try reweighting underrepresented city-tier/target combinations during training and verify the result on a new independent validation set. The small Tier-2 positive count makes these estimates indicative only.

### B9. Model versioning

| Version   | File         | Training data                               | Model               | Key hyperparameters                                                             |   Threshold |   Test ROC AUC |   Test F1 | Date       |
|:----------|:-------------|:--------------------------------------------|:--------------------|:--------------------------------------------------------------------------------|------------:|---------------:|----------:|:-----------|
| v1        | model_v1.pkl | data/processed/orders_model.csv (80% split) | Logistic Regression | {'C': 1, 'solver': 'liblinear', 'L2': True}                                     |      0.5000 |         0.7911 |    0.3429 | 2026-12-22 |
| v2        | model_v2.pkl | data/processed/orders_model.csv (80% split) | XGBoost             | {'subsample': 0.85, 'n_estimators': 150, 'max_depth': 2, 'learning_rate': 0.03} |      0.2000 |         0.7946 |    0.4255 | 2026-12-22 |
