import pandas as pd
from pathlib import Path
from src.data import read_orders

numeric_columns = [
    "order_value_inr",
    "delivery_distance_km",
    "actual_delivery_min",
    "restaurant_rating"
]

#

def five_number_summary(df):
    summary = df[numeric_columns].describe().T

    summary = summary[
        ["min", "25%", "50%", "75%", "max"]
    ]

    summary.columns = [
        "Minimum", "Q1", "Median", "Q3", "Maximum"
    ]

    summary["Skewness"] = df[numeric_columns].skew()

    return summary

def five_number_summary(df):
    summary = df[numeric_columns].describe().T

    summary = summary[
        ["min", "25%", "50%", "75%", "max"]
    ]

    summary.columns = [
        "Minimum", "Q1", "Median", "Q3", "Maximum"
    ]

    summary["Skewness"] = df[numeric_columns].skew()

    return summary


def detect_outliers(df):
    results = []

    for column in numeric_columns:

        q1 = df[column].quantile(0.25)
        q3 = df[column].quantile(0.75)

        iqr = q3 - q1

        lower_fence = q1 - 1.5 * iqr
        upper_fence = q3 + 1.5 * iqr

        outliers = df[
            (df[column] < lower_fence) |
            (df[column] > upper_fence)
        ]

        results.append({
            "Feature": column,
            "Q1": q1,
            "Q3": q3,
            "IQR": iqr,
            "Lower Fence": lower_fence,
            "Upper Fence": upper_fence,
            "Outlier Count": len(outliers)
        })

    return pd.DataFrame(results)

def correlation_analysis(df):

    numeric_df = df.select_dtypes(include="number")

    correlations = numeric_df.corr()["refund_requested"]

    correlations = correlations.sort_values(
        key=lambda x: x.abs(),
        ascending=False
    )

    return correlations.to_frame(
        name="Correlation"
    )

def refund_rate_by_group(df, column):

    result = df.groupby(column)["refund_requested"].agg(
        Total_Orders="count",
        Refund_Requests="sum",
        Refund_Rate="mean"
    )

    result["Refund_Rate"] *= 100

    return result.sort_values(
        "Refund_Rate",
        ascending=False
    )

def generate_eda_report(df):

    summary = five_number_summary(df)
    outliers = detect_outliers(df)
    correlations = correlation_analysis(df)

    city = refund_rate_by_group(df, "city_tier")
    payment = refund_rate_by_group(df, "payment_mode")
    weather = refund_rate_by_group(df, "weather")

    most_skewed = summary["Skewness"].abs().idxmax()

    report = f"""
# Exploratory Data Analysis

The analysis uses the raw orders dataset containing
{df.shape[0]} rows and {df.shape[1]} columns.

## 1. Five-Number Summary

{summary.to_markdown(floatfmt=".4f")}

The most skewed variable is {most_skewed}.
A small number of very expensive orders create
a long right tail in its distribution.

## 2. IQR Outlier Analysis

{outliers.to_markdown(index=False, floatfmt=".4f")}

Outliers are identified using the 1.5 x IQR rule.
No observations have been removed.

## 3. Correlation with Refund Requests

{correlations.to_markdown(floatfmt=".4f")}

Actual delivery time has the strongest positive
non-target correlation, while restaurant rating
has the strongest negative correlation.

The target self-correlation is included for reference.
Correlation does not imply causation.

## 4. Group-Wise Refund Rates

### By City Tier

{city.to_markdown(floatfmt=".3f")}

### By Payment Mode

{payment.to_markdown(floatfmt=".3f")}

### By Weather

{weather.to_markdown(floatfmt=".3f")}

Tier-2 cities, Cash on Delivery and rainy weather
have the highest observed refund rates within
their respective groups.
"""

    Path("docs/eda_findings.md").write_text(
        report.strip() + "\n",
        encoding="utf-8"
    )

    print("EDA report generated successfully.")

if __name__ == "__main__":

    orders = read_orders("data/raw/orders.csv")

    generate_eda_report(orders)



