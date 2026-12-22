
from pathlib import Path
import pandas as pd
import joblib

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

from src.data import read_orders


# Features required
SEGMENT_FEATURES = [
    "orders_last_90d",
    "avg_order_value_inr",
    "customer_tenure_days"
]


# Creates a customer dataset 
def create_customer_data(df):

    customers = df[
        ["customer_id"] + SEGMENT_FEATURES
    ].drop_duplicates(
        subset="customer_id"
    ).reset_index(drop=True)

    return customers


# Evaluates K-Means
def evaluate_clusters(scaled_data):

    results = []

    for k in range(2, 7):

        model = KMeans(
            n_clusters=k,
            random_state=42,
            n_init=10
        )

        labels = model.fit_predict(scaled_data)

        # Inertia measures within cluster squared distances
        inertia = model.inertia_

        # Silhouette measures cluster cohesion and separation
        silhouette = silhouette_score(
            scaled_data,
            labels
        )

        results.append({
            "K": k,
            "Inertia": inertia,
            "Silhouette Score": silhouette
        })

    return pd.DataFrame(results)


# Choose K by considering the inertia elbow and silhouette score
def choose_k(results):

    # Selects the K with the highest silhouette score
    silhouette_index = results["Silhouette Score"].idxmax()

    best_silhouette_k = int(
        results.loc[silhouette_index, "K"]
    )

    # Calculates the reduction in inertia 
    reductions = (
        results["Inertia"].shift(1) - results["Inertia"]
    )

    # Estimates the elbow 
    elbow_strength = reductions - reductions.shift(-1)

    elbow_index = elbow_strength.idxmax()

    elbow_k = int(results.loc[elbow_index, "K"])

    best_score = float(
        results.loc[silhouette_index, "Silhouette Score"]
    )

    elbow_score = float(
        results.loc[elbow_index, "Silhouette Score"]
    )

    # Prefer the inertia elbow if its silhouette is within 0.02
    if best_score - elbow_score <= 0.02:

        chosen_k = elbow_k

    else:

        chosen_k = best_silhouette_k

    reason = (
        f"The highest silhouette score was achieved at "
        f"K={best_silhouette_k} ({best_score:.4f}). "
        f"The estimated inertia elbow was at K={elbow_k}, "
        f"with a silhouette score of {elbow_score:.4f}. "
        f"K={chosen_k} was selected by preferring the elbow "
        f"when its silhouette score is within 0.02 of the best score."
    )

    return chosen_k, reason


# Creates a business profile
def create_segment_profiles(customers, orders):

    # Calculates customer count and average customer characteristics
    profiles = customers.groupby("segment").agg(
        Customer_Count=("customer_id", "count"),
        Mean_Orders_Last_90d=("orders_last_90d", "mean"),
        Mean_Order_Value=("avg_order_value_inr", "mean"),
        Mean_Tenure_Days=("customer_tenure_days", "mean")
    )

    # Calculates refund rate 
    refund_rates = (
        orders.groupby("segment")["refund_requested"].mean() * 100
    )

    profiles["Refund_Rate_Pct"] = refund_rates

    # Identifies segments with the highest frequency and spending
    frequent_segment = profiles["Mean_Orders_Last_90d"].idxmax()
    high_value_segment = profiles["Mean_Order_Value"].idxmax()
    newer_segment = profiles["Mean_Tenure_Days"].idxmin()

    # Assign descriptive business names
    names = []

    for segment in profiles.index:

        if segment == frequent_segment:
            name = "Frequent Customers"

        elif segment == high_value_segment:
            name = "High-Spend Customers"

        elif segment == newer_segment:
            name = "Newer Customers"

        else:
            name = f"Occasional Customers {segment}"

        names.append(name)

    profiles["Business_Name"] = names

    return profiles


# Executes the customer segmentation pipeline
if __name__ == "__main__":

    # Loads the processed orders dataset
    orders = read_orders(
        "data/processed/orders_features.csv"
    )

    # Creates one observation per unique customer
    customers = create_customer_data(orders)

    print("Customer dataset shape:", customers.shape)

    # Standardizes the 3 customer segmentation features
    scaler = StandardScaler()

    scaled_data = scaler.fit_transform(
        customers[SEGMENT_FEATURES]
    )

    # Evaluates different cluster counts
    results = evaluate_clusters(scaled_data)

    print("\nK-Means Evaluation:")
    print(results)

    # Chooses the final no of clusters
    chosen_k, reason = choose_k(results)

    print("\nSelected K:", chosen_k)
    print(reason)

    # The final K-Means model
    segmenter = KMeans(
        n_clusters=chosen_k,
        random_state=42,
        n_init=10
    )

    customers["segment"] = segmenter.fit_predict(
        scaled_data
    )

    # Creates the customer to segment table
    mapping = customers[
        ["customer_id", "segment"]
    ].copy()

    # attaches customer segment to all orders
    orders_model = orders.merge(
        mapping,
        on="customer_id",
        how="left",
        validate="many_to_one"
    )

    # Generates business profiles using customer and order level data
    profiles = create_segment_profiles(
        customers,
        orders_model
    )

    # Validates the resulting datasets
    assert customers["customer_id"].is_unique
    assert len(customers) == 1048
    assert len(orders_model) == 4000
    assert orders_model["segment"].isna().sum() == 0

    # Creates output directories if necessary
    Path("data/processed").mkdir(
        parents=True,
        exist_ok=True
    )

    Path("models").mkdir(
        parents=True,
        exist_ok=True
    )

    # Saves the customer to segment mapping
    mapping.to_csv(
        "data/processed/customer_segments.csv",
        index=False
    )

    # Saves the order level modelling dataset
    orders_model.to_csv(
        "data/processed/orders_model.csv",
        index=False
    )

    # Saves the fitted scaler and clustering model
    joblib.dump(
        {
            "scaler": scaler,
            "kmeans": segmenter,
            "features": SEGMENT_FEATURES
        },
        "models/segmenter.pkl"
    )

    # Generates the required customer segmentation report
    report = f"""
# Modelling Report

## Customer Segmentation

Customer segmentation was performed using
K-Means clustering on {len(customers)} unique customers.

The following three customer-level features were used:

- orders_last_90d
- avg_order_value_inr
- customer_tenure_days

The variables were standardized before clustering
because they have different numerical scales.

## K-Means Evaluation

{results.to_markdown(index=False, floatfmt=".4f")}

## Selection of K

{reason}

## Segment Profiles

{profiles.to_markdown(floatfmt=".3f")}

Customer characteristics are averaged at the customer
level. Refund rates are calculated at the order level
within each segment.

The fitted scaler and K-Means model are saved in
models/segmenter.pkl.
"""

    # Saves the segmentation results in the modelling report
    Path("docs/modelling_report.md").write_text(
        report.strip() + "\n",
        encoding="utf-8"
    )

    print("\nSegment Profiles:")
    print(profiles)

    print("\nModelling dataset shape:", orders_model.shape)
    print("Customer segmentation completed successfully.")
