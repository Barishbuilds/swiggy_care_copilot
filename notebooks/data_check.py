import pandas as pd

orders = pd.read_csv("data/raw/orders.csv")
tickets = pd.read_csv("data/raw/tickets.csv")

unique_orders = orders.drop_duplicates()

print("Orders shape:", orders.shape)
print("Tickets shape:", tickets.shape)
print("Duplicate rows:", orders.duplicated().sum())
print("Unique orders:", unique_orders["order_id"].nunique())
print("Unique customers:", unique_orders["customer_id"].nunique())
print("Refund requests:", unique_orders["refund_requested"].sum())
print("Refund rate:", unique_orders["refund_requested"].mean() * 100)

print("\nMissing values:")
print(orders.isna().sum())

print("\nTicket categories:")
print(tickets["category"].value_counts())