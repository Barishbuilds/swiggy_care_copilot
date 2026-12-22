from pathlib import Path
import sys
import numpy as np
import pandas as pd


def read_orders(path):
    return pd.read_csv(path)


def read_tickets(path):
    return pd.read_csv(path)

def audit_orders(df):
    audit = {
        "shape": df.shape,
        "data_types": df.dtypes.astype(str),
        "missing_values": df.isna().sum(),
        "duplicate_rows": int(df.duplicated().sum()),
        "numeric_summary": df.describe()
    }

    return audit

def generate_audit_report(df):
    audit = audit_orders(df)

    column_summary = pd.DataFrame({
        "Data Type": audit["data_types"],
        "Missing Values": audit["missing_values"]
    })

    report = (
        "# Data Audit Report\n\n"
        "## Environment\n\n"
        f"- Python: {sys.version.split()[0]}\n"
        f"- NumPy: {np.__version__}\n"
        f"- Pandas: {pd.__version__}\n\n"
        "## Dataset Overview\n\n"
        f"- Total rows: {audit['shape'][0]}\n"
        f"- Total columns: {audit['shape'][1]}\n"
        f"- Duplicate rows: {audit['duplicate_rows']}\n\n"
        "## Column Types and Missing Values\n\n"
        + column_summary.to_markdown()
        + "\n\n"
        "## Numerical Summary\n\n"
        + audit["numeric_summary"].T.to_markdown(
            floatfmt=".4f"
        )
        + "\n"
    )

    output_path = Path("docs/data_audit.md")

    output_path.write_text(report, encoding="utf-8")

    print(report)

if __name__ == "__main__":
    orders = read_orders("data/raw/orders.csv")

    generate_audit_report(orders)

    