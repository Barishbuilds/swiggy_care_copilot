# Swiggy Care Copilot — Part A: Exploratory Data Analysis (Commit 3)

Act as a senior data scientist and Python engineer. Complete Part A, Task 4 of my Swiggy Care Copilot project by directly implementing all required changes in my existing local project.

## 1. Local development environment

Project directory:

F:\Built_Projects\swiggy_care_copilot

GitHub repository:

https://github.com/Barishbuilds/swiggy_care_copilot

Branch: main

Latest verified commit: c446e308869e63d883b2cedfc227feb06721198f

The first two commits have been completed and independently verified.

You are authorized to create, edit, execute, test and debug files directly within this local project directory.

Do not merely suggest code or provide implementation instructions. Complete the implementation locally.

Use the existing .venv environment and installed dependencies. Do not create another project, virtual environment, branch or worktree.

## 2. Inspect the existing implementation

Before making changes:

- Inspect the local repository and existing source files.
- Read src/data.py, notebooks/data_check.py, docs/data_audit.md, requirements.txt and README.md.
- Inspect the raw datasets and their schemas.
- Check the current Git branch, commit history and working tree.
- Verify installed Python package versions.
- Record SHA-256 hashes of src/generate_data.py and all three raw dataset files.
- Preserve unrelated local changes.

The original dataset generator and raw datasets have already been independently verified against the assignment.

## 3. Implement Exploratory Data Analysis

Create src/eda.py and implement reusable, understandable functions for the following tasks.

Reuse read_orders() from the existing src/data.py module.

### A. Descriptive statistical analysis

For the following columns:

- order_value_inr
- delivery_distance_km
- actual_delivery_min
- restaurant_rating

Calculate:

- Minimum
- First quartile (Q1)
- Median
- Third quartile (Q3)
- Maximum
- Skewness

Identify the most skewed variable using the absolute magnitude of its skewness.

Explain the finding using the actual calculated results.

Handle missing numerical observations appropriately without imputing them.

### B. IQR-based outlier detection

For each of the four numerical columns, calculate:

- Q1 and Q3
- Interquartile range
- Lower fence: Q1 - 1.5 × IQR
- Upper fence: Q3 + 1.5 × IQR
- Lower outlier count
- Upper outlier count
- Total outlier count

Use strict inequalities when identifying outliers.

Do not remove, cap or modify outlier observations.

### C. Correlation analysis

Calculate Pearson correlation between every numerical feature and refund_requested.

Sort by absolute correlation in descending order while preserving signed correlation values.

Include the target's self-correlation as a separately labelled reference.

Explain the strongest relationships using actual computed values. Do not interpret correlation as causation.

### D. Group-wise refund analysis

Use Pandas group-by aggregation to calculate refund rates across:

- city_tier
- payment_mode
- weather

For every group, report:

- Total order count
- Refund-request count
- Refund rate percentage

Provide business interpretations based on actual results.

## 4. Dataset handling

Use the raw dataset containing 4,080 rows as the primary EDA dataset for consistency with the existing data audit.

Also perform a clearly labelled sensitivity analysis using an in-memory deduplicated dataset containing 4,000 unique orders.

Compare:

- Overall refund rate.
- IQR outlier counts.
- Group-wise refund rates.

Do not modify the original dataset or save any cleaned dataset during this milestone.

Formal data cleaning and feature engineering will be handled during the fourth commit.

## 5. Generate the EDA report locally

Implement automatic Markdown report generation and write the calculated findings directly into:

docs/eda_findings.md

The report must contain:

- Analysis objective
- Dataset description and analysis basis
- Five-number summary and skewness
- IQR outlier analysis
- Numerical correlation analysis
- Refund rates by city tier
- Refund rates by payment mode
- Refund rates by weather
- Deduplicated sensitivity analysis
- Key business findings
- Limitations

All numbers must be calculated by executing the implementation on the actual project dataset.

Do not hard-code expected results.

Ensure the complete analysis and report can be reproduced by executing:

python -m src.eda

## 6. Complete the local README

The current README.md contains five headings without meaningful content.

Edit the existing local README.md and complete:

- Overview
- Setup
- How to reproduce
- Repository layout
- Versions used

Include the project's intended functionality, actual development progress, verified dependency versions and Windows virtual environment setup instructions.

Document these reproduction commands in order:

python src/generate_data.py

python -m src.data

python -m src.eda

Explain that the raw-data generation command is for reproduction from scratch and that existing verified raw data does not need regeneration during normal development.

Clearly state that the dataset is synthetic and the project is not affiliated with Swiggy.

Do not claim that future components have already been implemented.

## 7. Local testing and debugging

Create appropriate lightweight automated tests using the Python standard library or existing installed dependencies.

Verify:

- Five-number summary calculations.
- Skewness calculations.
- IQR formulas and outlier boundaries.
- Missing-value handling.
- Correlation calculations and sorting.
- Group-wise refund-rate calculations.
- Reconciliation of group counts.
- Correct report generation.
- Deterministic report reproduction.
- Compatibility with the previous data-audit implementation.

Run the actual code and tests locally.

Resolve any errors found within the scope of this milestone.

Verify these known dataset properties:

- 4,080 raw orders.
- 21 order columns.
- 80 exact duplicates.
- 4,000 unique orders.
- 427 refund requests among unique orders.
- 10.675% refund rate among unique orders.

These values are verification references only. They must not be hard-coded into the analysis implementation.

## 8. Local change restrictions

Do not modify:

- src/generate_data.py
- data/raw/orders.csv
- data/raw/tickets.csv
- data/raw/policies.md
- Previous functional components unless a necessary integration correction is identified and documented.

Do not begin:

- Data cleaning
- Feature engineering
- Customer segmentation
- Model training
- NLP
- RAG
- Agent development
- API development

Do not use paid services, external APIs or unnecessary dependencies.

## 9. Pre-commit audit

Once all local implementation and testing are complete, perform a comprehensive self-audit.

Provide a report containing:

1. Implementation summary.
2. Assignment requirements mapped to PASS, FAIL or PENDING.
3. List of every locally created or modified file.
4. Explanation of important implementation decisions.
5. Actual commands executed and exit codes.
6. Automated test results.
7. Complete EDA results.
8. Raw versus deduplicated analysis results.
9. Before-and-after SHA-256 hashes of all protected files.
10. Confirmation that the previous data audit remains functional.
11. README compliance verification.
12. Known limitations and outstanding issues.
13. Output of git status --short.
14. Output of git diff --stat.
15. Output of git diff --check.

Additionally, provide the full contents of newly created source and test files, the generated EDA report, and the proposed changes to tracked files for independent review.

Suggest the following commit message:

Part A: Perform exploratory data analysis and document statistical findings

## 10. Mandatory stopping point

All changes must be implemented and saved directly in the existing local project folder.

Do not execute git add, git commit, git push, git amend, git rebase or create another branch.

Leave the implemented changes in the local working tree.

Stop after completing the implementation, testing and pre-commit audit.

Report the final status as:

READY_FOR_INDEPENDENT_REVIEW

Or, if unresolved issues remain:

BLOCKED_PENDING_RESOLUTION

Wait for my explicit authorization before committing or pushing anything.