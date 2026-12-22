
from pathlib import Path
import sys
import numpy as np
import pandas as pd


# Loads the raw orders dataset
def read_orders(path):
    return pd.read_csv(path)


# Loads the customer support tickets dataset
def read_tickets(path):
    return pd.read_csv(path)


# Examines the structure and quality of the raw orders dataset
def audit_orders(df):
    audit = {
        "shape": df.shape,
        "data_types": df.dtypes.astype(str),
        "missing_values": df.isna().sum(),
        "duplicate_rows": int(df.duplicated().sum()),
        "numeric_summary": df.describe()
    }

    return audit


# Cleans the orders dataset without changing the original DataFrame
def clean_orders(df):

    # Removes exact duplicate rows, keeping the first occurrence
    cleaned = df.drop_duplicates(
        keep="first"
    ).reset_index(drop=True).copy()

    # Converts order_date from string to datetime
    cleaned["order_date"] = pd.to_datetime(
        cleaned["order_date"],
        format="%d-%m-%Y"
    )

    # Calculates median values for missing-value imputation
    rating_median = cleaned["restaurant_rating"].median()
    age_median = cleaned["customer_age"].median()

    # Fills missing restaurant ratings with the median rating
    cleaned["restaurant_rating"] = (
        cleaned["restaurant_rating"].fillna(rating_median)
    )

    # Fills missing customer ages with the median age
    cleaned["customer_age"] = (
        cleaned["customer_age"].fillna(age_median)
    )

    # Calculates the interquartile range of order values
    q1 = cleaned["order_value_inr"].quantile(0.25)
    q3 = cleaned["order_value_inr"].quantile(0.75)

    iqr = q3 - q1

    # Calculates the lower and upper outlier boundaries
    lower_fence = q1 - 1.5 * iqr
    upper_fence = q3 + 1.5 * iqr

    # Flags unusual order values instead of deleting them
    cleaned["is_high_value_order"] = (
        (cleaned["order_value_inr"] < lower_fence) |
        (cleaned["order_value_inr"] > upper_fence)
    )

    return cleaned


# Generates the raw data audit and document cleaning decisions
def generate_audit_report(df):

    audit = audit_orders(df)

    # Combines data types and missing-value counts
    column_summary = pd.DataFrame({
        "Data Type": audit["data_types"],
        "Missing Values": audit["missing_values"]
    })

    # Calculates statistics from the deduplicated dataset
    unique_orders = df.drop_duplicates(keep="first")

    rating_median = unique_orders["restaurant_rating"].median()
    age_median = unique_orders["customer_age"].median()

    q1 = unique_orders["order_value_inr"].quantile(0.25)
    q3 = unique_orders["order_value_inr"].quantile(0.75)

    iqr = q3 - q1

    lower_fence = q1 - 1.5 * iqr
    upper_fence = q3 + 1.5 * iqr

    cleaned = clean_orders(df)

    # Generates the Markdown audit report
    report = f"""
# Data Audit Report

## Environment

- Python: {sys.version.split()[0]}
- NumPy: {np.__version__}
- Pandas: {pd.__version__}

## Raw Dataset Overview

- Total rows: {audit["shape"][0]}
- Total columns: {audit["shape"][1]}
- Duplicate rows: {audit["duplicate_rows"]}

## Column Types and Missing Values

{column_summary.to_markdown()}

## Numerical Summary

{audit["numeric_summary"].T.to_markdown(floatfmt=".4f")}

## Data Cleaning Decisions

### Duplicate Removal

Removed {audit["duplicate_rows"]} exact duplicate rows,
preserving the first occurrence of each observation.

### Date Conversion

Converted order_date into a datetime column using
the explicit format %d-%m-%Y.

### Missing Value Treatment

| Column | Imputation Statistic | Value |
|---|---|---:|
| restaurant_rating | Median | {rating_median} |
| customer_age | Median | {age_median} |

The median restaurant rating represents a typical
rating and is relatively resistant to unusually low
or high observations.

The median customer age represents the central age
of customers without being strongly influenced
by extreme observations.

### Outlier Treatment

- Q1: {q1}
- Q3: {q3}
- IQR: {iqr}
- Lower fence: {lower_fence}
- Upper fence: {upper_fence}
- Flagged orders: {cleaned["is_high_value_order"].sum()}

The 1.5 x IQR rule was used to identify unusual
order values.

Deleting these observations could remove legitimate
high-value transactions and potentially useful
information for refund-risk prediction.

Therefore, all orders were retained and flagged using
the boolean column is_high_value_order.

## Cleaned Dataset Summary

- Total rows: {cleaned.shape[0]}
- Total columns: {cleaned.shape[1]}
- Missing values: {cleaned.isna().sum().sum()}
- Duplicate order IDs: {cleaned["order_id"].duplicated().sum()}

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
"""

    # Saves the report in Markdown format
    Path("docs/data_audit.md").write_text(
        report.strip() + "\n",
        encoding="utf-8"
    )

    print(report)


# Runs the cleaning and audit pipeline
if __name__ == "__main__":

    orders = read_orders("data/raw/orders.csv")

    cleaned = clean_orders(orders)

    # Creates the output directory if it does not exist
    Path("data/processed").mkdir(
        parents=True,
        exist_ok=True
    )

    # Saves the cleaned dataset without the DataFrame index
    cleaned.to_csv(
        "data/processed/orders_clean.csv",
        index=False,
        date_format="%Y-%m-%d"
    )

    # Generates the updated audit report
    generate_audit_report(orders)

    print("Cleaned dataset saved successfully.")
    print("Dataset shape:", cleaned.shape)
