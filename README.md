# Swiggy Care Copilot

## Overview

Swiggy Care Copilot is an end-to-end data science and AI engineering project designed to predict refund risk, classify customer support tickets and provide care-policy assistance.

The project consists of six parts:

- Part A: Repository foundation, data audit, cleaning and feature engineering.
- Part B: Customer segments and refund-risk modelling.
- Part C: Ticket text classification.
- Part D: Policy retrieval and grounded answers.
- Part E: Care agent with tools and memory.
- Part F: API serving, batch versus real-time prediction and model documentation.

All data used in this project is synthetic. This project is not affiliated with Swiggy.

## Setup

Create a virtual environment:

`python -m venv .venv`

Activate the environment on Windows:

`.\.venv\Scripts\Activate.ps1`

Install the dependencies:

`python -m pip install -r requirements.txt`

## How to reproduce

Run the following commands from the project root in the given order:

1. Generate synthetic datasets: `python src/generate_data.py`
2. Generate data audit and cleaned orders: `python -m src.data`
3. Generate EDA report: `python -m src.eda`
4. Generate engineered features: `python -m src.features`
5. Generate customer segments and modelling data: `python -m src.segments`
6. Train, evaluate and save refund-risk models: `python -m src.train`
7. Set `RISK_THRESHOLD` in `src/predict.py` to the threshold reported by training.

The existing raw datasets do not need to be regenerated during normal development.

Additional reproduction commands will be added as the remaining project components are implemented.

## Repository layout

| Path | Description |
|---|---|
| data/raw/ | Original synthetic datasets |
| data/processed/ | Cleaned and engineered datasets |
| src/ | Reusable Python modules |
| notebooks/ | Data exploration |
| models/ | Trained models and model registry |
| prompts/ | System prompt templates |
| docs/ | Data analysis and evaluation reports |
| app.py | Planned FastAPI application |
| requirements.txt | Pinned Python dependencies |

## Versions used

| Package | Version |
|---|---|
| Python | 3.12.8 |
| NumPy | 2.5.5 |
| Pandas | 3.1.2 |
| Tabulate | 0.10.0 |

All pinned dependencies are recorded in requirements.txt.

## Development status

Part A and Part B have been implemented, including synthetic data
generation, data auditing, exploratory data analysis, data cleaning,
feature engineering, customer segmentation, refund-risk modelling,
hyperparameter tuning, fairness evaluation and model versioning.

Ticket text classification, policy retrieval, the care agent and
API serving are under development.

