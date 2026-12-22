
import pandas as pd
from src.data import read_orders


# Generates features from the cleaned orders dataset
def build_features(df):

    features = df.copy()

    features["order_date"] = pd.to_datetime(
        features["order_date"],
        format="%Y-%m-%d"
    )

    # DATE-TIME FEATURES

    # Extracts the month of the order
    features["order_month"] = (
        features["order_date"].dt.month
    )

    # Extracts day of week, where Monday = 0 and Sunday = 6
    features["order_dayofweek"] = (
        features["order_date"].dt.dayofweek
    )

    # Identifies orders placed on Saturday or Sunday
    features["is_weekend"] = (
        features["order_dayofweek"].isin([5, 6])
    )

    # DERIVED NUMERICAL FEATURES

    # Calculates the delivery delay in minutes
    features["delay_min"] = (
        features["actual_delivery_min"] -
        features["promised_eta_min"]
    )

    # Calculates the delay relative to the promised delivery time
    features["delay_ratio"] = (
        features["delay_min"] /
        features["promised_eta_min"]
    )

    # Calculates the average monetary value per ordered item
    features["value_per_item"] = (
        features["order_value_inr"] /
        features["items_count"]
    )

    # DISTANCE BINNING

    # Converts continuous delivery distances into four categories
    features["distance_band"] = pd.cut(
        features["delivery_distance_km"],
        bins=[0, 3, 6, 10, float("inf")],
        labels=[
            "Short",
            "Medium",
            "Long",
            "Very Long"
        ],
        include_lowest=True
    )

    # ORDINAL ENCODING

    # Preserves the meaningful ranking of membership levels
    membership_mapping = {
        "Basic": 0,
        "Silver": 1,
        "Gold": 2
    }

    features["membership_level_code"] = (
        features["membership_level"].map(
            membership_mapping
        )
    )

    # ONE-HOT ENCODING

    # Defines the categories used in the supplied data generator
    # This ensures consistent feature columns during prediction
    categories = {
        "city_tier": [
            "Metro",
            "Tier-2"
        ],
        "cuisine_category": [
            "North Indian",
            "South Indian",
            "Biryani",
            "Fast Food",
            "Desserts",
            "Chinese"
        ],
        "payment_mode": [
            "UPI",
            "Card",
            "Cash on Delivery",
            "Wallet"
        ],
        "weather": [
            "Clear",
            "Rain"
        ]
    }

    # Creates a separate table for categorical encoding
    categorical = features[list(categories)].copy()

    # Preserves all known categories, even for single-order predictions
    for column, values in categories.items():

        categorical[column] = pd.Categorical(
            categorical[column],
            categories=values
        )

    # Generates binary indicator columns
    encoded = pd.get_dummies(
        categorical,
        dtype=int
    )

    # Adds encoded columns while retaining the original order details
    features = pd.concat(
        [features, encoded],
        axis=1
    )

    return features


# Executes the feature engineering pipeline
if __name__ == "__main__":

    # Loads the cleaned dataset
    cleaned = read_orders(
        "data/processed/orders_clean.csv"
    )

    # Generates all required features
    features = build_features(cleaned)

    # Saves the completed feature dataset
    features.to_csv(
        "data/processed/orders_features.csv",
        index=False,
        date_format="%Y-%m-%d"
    )

    print("Feature dataset saved successfully.")
    print("Dataset shape:", features.shape)

