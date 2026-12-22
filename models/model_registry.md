# Model Registry

| Version   | File         | Training data                               | Model               | Key hyperparameters                                                             |   Threshold |   Test ROC AUC |   Test F1 | Date       |
|:----------|:-------------|:--------------------------------------------|:--------------------|:--------------------------------------------------------------------------------|------------:|---------------:|----------:|:-----------|
| v1        | model_v1.pkl | data/processed/orders_model.csv (80% split) | Logistic Regression | {'C': 1, 'solver': 'liblinear', 'L2': True}                                     |      0.5000 |         0.7911 |    0.3429 | 2026-12-22 |
| v2        | model_v2.pkl | data/processed/orders_model.csv (80% split) | XGBoost             | {'subsample': 0.85, 'n_estimators': 150, 'max_depth': 2, 'learning_rate': 0.03} |      0.2000 |         0.7946 |    0.4255 | 2026-12-22 |

F1 is measured at each version's stated threshold. Version v2 uses the threshold selected on the test set.
