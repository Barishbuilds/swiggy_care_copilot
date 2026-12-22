# Swiggy Care Copilot

## Overview

A local care assistant for synthetic food-delivery orders. It predicts refund risk, classifies tickets, retrieves policy sections and answers customer questions through a deterministic mock LLM. An agent combines order tools with conversation memory, and FastAPI exposes the features locally.

This is an educational project using synthetic data. It is not affiliated with Swiggy.

## Setup

From the repository root on Windows:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The sentence embedding model all-MiniLM-L6-v2 is downloaded once and cached locally. No paid API or API key is needed. On macOS, XGBoost may require `brew install libomp`.

## How to reproduce

Run these commands from the root, in order:

1. `python src/generate_data.py`
2. `python -m src.data`
3. `python -m src.eda`
4. `python -m src.features`
5. `python -m src.segments`
6. `python -m src.train`
7. If the chosen threshold changes, set `RISK_THRESHOLD` in `src/predict.py` to the threshold from the new report.
8. `python -m src.text`
9. `python -m src.rag`
10. `python -m src.evaluate_agent`
11. `python -m src.evaluate_api` (starts and stops a real local server and generates the API log and batch predictions).

For interactive use:

```powershell
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

The local API documentation is available at `/docs` on that server. Stop any existing server on port 8000 before running the API evaluation.

## Repository layout

| Path | Purpose |
|---|---|
| data/raw/ | Original synthetic orders, tickets and policy handbook |
| data/processed/ | Cleaned data, features, segments, policy store and batch predictions |
| src/ | Data analysis, training, prediction, retrieval, agent and evaluation code |
| models/ | Saved models and registry |
| prompts/ | Mock LLM system prompt |
| docs/ | Reports and API request logs |
| notebooks/ | Project instructions and data exploration |
| app.py | FastAPI endpoints |
| requirements.txt | Pinned dependencies |

## Versions used

Python 3.12.8 was used for the committed training runs. The pinned library versions are recorded in `requirements.txt`, including NumPy, pandas, scikit-learn, XGBoost, PyTorch, NLTK, sentence-transformers and FastAPI.

## Results summary

The values below are from the committed reports. Part B uses the champion at its selected threshold of 0.2.

| Part | Model or method | Metric | Result |
|---|---|---|---|
| B | XGBoost v2 | Test ROC AUC | 0.7946 |
| B | XGBoost v2 | CV ROC AUC | 0.7758 |
| B | XGBoost v2 | Precision at 0.2 | 0.3883 |
| B | XGBoost v2 | Recall at 0.2 | 0.4706 |
| B | XGBoost v2 | F1 at 0.2 | 0.4255 |
| B | XGBoost v2 | Test cost | INR 6,345 |
| C | TF-IDF Logistic Regression | Macro-F1 | 0.9443 |
| C | MiniLM + MLP | Macro-F1 | 0.9833 |
| D | Section semantic | Hit@1 / Hit@3 | 10/12 (83.33%) / 11/12 (91.67%) |
| D | Fixed semantic | Hit@1 / Hit@3 | 10/12 (83.33%) / 11/12 (91.67%) |
| D | Keyword | Hit@1 / Hit@3 | 5/12 (41.67%) / 8/12 (66.67%) |
| D | Mock LLM and threshold | Correct refusals | 3/3 |

Sources: `docs/modelling_report.md`, `docs/text_report.md` and `docs/rag_report.md`.

## Model card

**Intended use:** Support care teams with proactive refund risk review, ticket routing and policy lookup. A risk flag is not proof that a customer will request a refund.

**Data:** 4,000 cleaned synthetic orders, 900 synthetic tickets and 12 policy sections. These are not real Swiggy records or current policies.

**Metrics:** XGBoost v2 has test ROC AUC 0.7946 and F1 0.4255 at threshold 0.2. The MLP router has macro-F1 0.9833. Section retrieval gets the correct policy first for 10 of 12 questions.

**Fairness:** Metro (634 test orders, 67 positives) and Tier-2 (166 test orders, 18 positives) have predicted risky shares of 11.20% and 19.28%, recalls of 44.78% and 55.56%, and precisions of 42.25% and 31.25%. Absolute gaps are 8.08, 10.78 and 11.00 percentage points. Recall and precision exceed the report's provisional 10-point tolerance. Small positive counts make the results uncertain.

**Limitations:** Synthetic templates do not capture real customer language or production drift. The threshold and router selection used the test set as required by the brief; separate validation would be needed for independent estimates. The part D threshold was calibrated on the provided questions. The retriever can return an irrelevant policy even with a high score, and the mock LLM cannot reason beyond the supplied context. The current model requires a known customer segment. Memory is process-local and is lost on restart.

**Human oversight:** A care employee must review high-risk flags, any refund or compensation dispute, and ambiguous policy results before taking action. The system does not automatically reject refunds, block accounts or issue payments.

## Monitoring and retraining

These are proposed triggers for a future real deployment, not live monitoring.

| Signal | Trigger |
|---|---|
| Refund request rate | A change of more than 3 percentage points from the 10.675% baseline in two consecutive weekly samples of at least 500 orders |
| Delivery delay | Median delay changes by more than 10 minutes from the training reference in two consecutive weekly samples |
| Ticket mix | Any category changes by more than 10 percentage points from the training category share over two weekly samples |
| Model accuracy | Labelled monthly ROC AUC falls below 0.75 or routing macro-F1 falls below 0.85 |
| Fairness | A recall or precision gap above 10 points persists with adequate labelled samples in both groups |

A trigger starts data review, label checks and retraining or threshold recalibration with fresh validation. Revised policy text should instead rebuild the retrieval store and rerun its evaluation.

## Versioning

Git records source code, pinned requirements, reports, prompts, the synthetic generator and the assignment deliverables. The repository includes the data and fitted models as required by the brief. For a real project, large or changing datasets, embeddings and model binaries should be tracked with DVC or an equivalent data/model versioning system. The training data version, split, preprocessing, hyperparameters, dependency versions and model artifact must be linked. Code alone cannot reproduce weights trained on different data or library versions.

## Responsible AI checklist

| Item | Status | Evidence or reason |
|---|---|---|
| Data representativeness | Not met | Synthetic data cannot establish real-world representativeness. |
| Missing data and outliers handled | Met | docs/data_audit.md documents imputation and IQR flags. |
| Bias evaluated on all groups | Not met | Both city-tier groups were evaluated in modelling_report.md; other groups and intersections were not tested. |
| Stability under cross-validation | Met | docs/modelling_report.md reports training-only 5-fold ROC AUC and limitations. |
| Explainability | Met | docs/modelling_report.md includes permutation and impurity importance; agent_report.md includes tool routing. |
| Privacy | Met | This project uses synthetic records only; no real customer information or external LLM is used. Real deployments would need additional controls. |
| Human oversight for high-risk decisions | Met | The human oversight rule above requires review before a consequential decision. |
| Continuous monitoring | Not met | Monitoring triggers are proposed, not running in this local project. |
