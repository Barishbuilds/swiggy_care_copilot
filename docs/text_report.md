# Ticket text classification

## Text cleaning

| Original                                                                                                                                  | Cleaned                                                                                                                              |
|:------------------------------------------------------------------------------------------------------------------------------------------|:-------------------------------------------------------------------------------------------------------------------------------------|
| the wallet payment did not go through yet money is gone, also unable to update my delivery address in the application                     | the wallet payment did not go through yet money is gone also unable to update my delivery address in the application                 |
| the promo code field does not load and the screen goes blank, need a quick solution                                                       | the promo code field does not load and the screen goes blank need a quick solution                                                   |
| I have been waiting since 46 minutes beyond the promised time, please help                                                                | i have been waiting since minutes beyond the promised time please help                                                               |
| Cancelled my order last week and the money has not returned, also they packed the wrong item and forgot the extra side, this is urgent!!! | cancelled my order last week and the money has not returned also they packed the wrong item and forgot the extra side this is urgent |
| food still has not reached me after waiting so long, kindly resolve                                                                       | food still has not reached me after waiting so long kindly resolve                                                                   |

| Word     | Porter stem   | Lemma    |
|:---------|:--------------|:---------|
| delivery | deliveri      | delivery |
| charged  | charg         | charge   |
| received | receiv        | receive  |

Porter stemming was chosen to bring similar word forms together without needing a separate linguistic model. The stems need not be dictionary words because the task is routing, not generating text.

## Bag of Words and TF-IDF

| Matrix       |   Vocabulary | Shape      |   Zero cells (%) |
|:-------------|-------------:|:-----------|-----------------:|
| Bag of Words |          170 | (900, 170) |          96.1255 |
| TF-IDF       |          170 | (900, 170) |          96.1255 |

Ticket T0545: I was promised a refund but nothing has come back to my account, very disappointed!!!

Preprocessed: promis refund come account disappoint

TF = 1/5 = 0.20000000.  
IDF = ln(900/129) = 1.94258236.  
TF-IDF = TF × IDF = 0.38851647.

| Term       |   Manual TF-IDF |
|:-----------|----------------:|
| come       |      0.71670379 |
| promis     |      0.56268214 |
| account    |      0.52254800 |
| disappoint |      0.50794298 |
| refund     |      0.38851647 |

These full-corpus matrices are descriptive only; the classifier fits its own vectorizer on training tickets.

## Class balance

| category              |   Count |
|:----------------------|--------:|
| app_or_account        |     150 |
| food_quality          |     150 |
| late_delivery         |     150 |
| payment_failure       |     150 |
| refund_status         |     150 |
| wrong_or_missing_item |     150 |

## TF-IDF and logistic regression

720 training and 180 test tickets; stratified split, seed 42.

|                       |   precision |   recall |   f1-score |
|:----------------------|------------:|---------:|-----------:|
| app_or_account        |      0.9032 |   0.9333 |     0.9180 |
| food_quality          |      1.0000 |   0.9000 |     0.9474 |
| late_delivery         |      0.9355 |   0.9667 |     0.9508 |
| payment_failure       |      0.9375 |   1.0000 |     0.9677 |
| refund_status         |      0.9643 |   0.9000 |     0.9310 |
| wrong_or_missing_item |      0.9355 |   0.9667 |     0.9508 |

Macro-F1: 0.9443

|                       |   app_or_account |   food_quality |   late_delivery |   payment_failure |   refund_status |   wrong_or_missing_item |
|:----------------------|-----------------:|---------------:|----------------:|------------------:|----------------:|------------------------:|
| app_or_account        |               28 |              0 |               1 |                 1 |               0 |                       0 |
| food_quality          |                1 |             27 |               0 |                 0 |               1 |                       1 |
| late_delivery         |                1 |              0 |              29 |                 0 |               0 |                       0 |
| payment_failure       |                0 |              0 |               0 |                30 |               0 |                       0 |
| refund_status         |                1 |              0 |               0 |                 1 |              27 |                       1 |
| wrong_or_missing_item |                0 |              0 |               1 |                 0 |               0 |                      29 |

## Sentence embeddings and PyTorch

Embedding shape: (900, 384). Architecture: 384 → 64 → 6 with ReLU and dropout (0.2). Adam learning rate 0.003, weight decay 0.0001; dropout and weight decay reduce reliance on individual weights. CrossEntropyLoss uses raw logits and integer labels. 100 epochs.

|      Epoch |   Training loss |
|-----------:|----------------:|
|  10.000000 |        1.545869 |
|  20.000000 |        1.097421 |
|  30.000000 |        0.640164 |
|  40.000000 |        0.345124 |
|  50.000000 |        0.224289 |
|  60.000000 |        0.167129 |
|  70.000000 |        0.122317 |
|  80.000000 |        0.104767 |
|  90.000000 |        0.089877 |
| 100.000000 |        0.071999 |

|                       |   precision |   recall |   f1-score |
|:----------------------|------------:|---------:|-----------:|
| app_or_account        |      0.9677 |   1.0000 |     0.9836 |
| food_quality          |      1.0000 |   0.9667 |     0.9831 |
| late_delivery         |      1.0000 |   0.9667 |     0.9831 |
| payment_failure       |      1.0000 |   1.0000 |     1.0000 |
| refund_status         |      0.9667 |   0.9667 |     0.9667 |
| wrong_or_missing_item |      0.9677 |   1.0000 |     0.9836 |

Macro-F1: 0.9833

|                       |   app_or_account |   food_quality |   late_delivery |   payment_failure |   refund_status |   wrong_or_missing_item |
|:----------------------|-----------------:|---------------:|----------------:|------------------:|----------------:|------------------------:|
| app_or_account        |               30 |              0 |               0 |                 0 |               0 |                       0 |
| food_quality          |                0 |             29 |               0 |                 0 |               1 |                       0 |
| late_delivery         |                1 |              0 |              29 |                 0 |               0 |                       0 |
| payment_failure       |                0 |              0 |               0 |                30 |               0 |                       0 |
| refund_status         |                0 |              0 |               0 |                 0 |              29 |                       1 |
| wrong_or_missing_item |                0 |              0 |               0 |                 0 |               0 |                      30 |

Loss changed from 1.5459 at epoch 10 to 0.0720 at epoch 100; evaluation-mode train/test losses are 0.0581/0.0742. Train macro-F1 0.9944 versus test 0.9833 (gap 0.0111) does not show a large gap under a 0.05 descriptive tolerance.

## Comparison and error analysis

|                       |   TF-IDF |    MLP |
|:----------------------|---------:|-------:|
| app_or_account        |   0.9180 | 0.9836 |
| food_quality          |   0.9474 | 0.9831 |
| late_delivery         |   0.9508 | 0.9831 |
| payment_failure       |   0.9677 | 1.0000 |
| refund_status         |   0.9310 | 0.9667 |
| wrong_or_missing_item |   0.9508 | 0.9836 |
| Macro-F1              |   0.9443 | 0.9833 |

Routing choice: MLP, based on held-out macro-F1 (TF-IDF wins ties for simplicity). This test-set choice is required by the assignment, so a new test set would be needed for an unbiased estimate.

| Classifier   | Ticket                                                                                                                                                       | True          | Predicted             | Likely cause                                                    |
|:-------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------|:--------------|:----------------------|:----------------------------------------------------------------|
| MLP          | Cancelled my order last week and the money has not returned, also they packed the wrong item and forgot the extra side, this is urgent!!!                    | refund_status | wrong_or_missing_item | Second complaint after 'also' can distract from the main issue. |
| MLP          | The food was cold and tasted stale when it arrived, also i was promised a refund but nothing has come back to my account, this is urgent!!!                  | food_quality  | refund_status         | Second complaint after 'also' can distract from the main issue. |
| MLP          | the delivery partner is taking forever and the tracker is stuck, also the promo code field does not load and the screen goes blank                           | late_delivery | app_or_account        | Second complaint after 'also' can distract from the main issue. |
| TF-IDF       | refund shows processed but I have not received it in my bank, also transaction declined error but balance reduced, thanks                                    | refund_status | payment_failure       | Second complaint after 'also' can distract from the main issue. |
| TF-IDF       | cancelled my order last week and the money has not returned, also the app crashes every time I open the cart, thanks order #ORD000755 @support #worstservice | refund_status | app_or_account        | Second complaint after 'also' can distract from the main issue. |

Distinct errors shown: 5.

## Routing check

Example: my order has not arrived and it is late

Category: late_delivery; confidence: 0.9889.
