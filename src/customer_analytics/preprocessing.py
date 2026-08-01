"""Transaction cleaning with an auditable quality report."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class DataQualityReport:
    """Counts recorded at each important cleaning decision."""

    input_rows: int
    duplicate_rows: int
    missing_customer_rows: int
    cancellation_rows: int
    invalid_value_rows: int
    output_purchase_rows: int
    output_customer_count: int
    min_date: str
    max_date: str

    def to_dict(self) -> dict[str, object]:
        """Return a serialisable representation."""
        return asdict(self)


def clean_transactions(frame: pd.DataFrame) -> tuple[pd.DataFrame, DataQualityReport]:
    """Standardise types, flag returns, and retain valid positive purchases.

    Cancellations and invalid records are not silently reinterpreted: their
    counts are captured in the returned quality report. Features derived from
    returns use pre-filter flags before the valid-purchase table is selected.
    """
    data = frame.copy()
    input_rows = len(data)
    duplicate_rows = int(data.duplicated().sum())
    data = data.drop_duplicates().copy()

    data["invoice_date"] = pd.to_datetime(data["invoice_date"], errors="coerce")
    data["quantity"] = pd.to_numeric(data["quantity"], errors="coerce")
    data["unit_price"] = pd.to_numeric(data["unit_price"], errors="coerce")
    data["customer_id"] = data["customer_id"].astype("string").str.replace(r"\.0$", "", regex=True)
    data["invoice_id"] = data["invoice_id"].astype("string")
    data["stock_code"] = data["stock_code"].astype("string")
    data["country"] = data["country"].fillna("Unknown").astype("string")
    data["description"] = data["description"].fillna("UNKNOWN").astype("string").str.strip()

    missing_customer = data["customer_id"].isna() | data["customer_id"].eq("<NA>")
    cancellation = data["invoice_id"].str.upper().str.startswith("C", na=False) | data[
        "quantity"
    ].lt(0)
    invalid_value = (
        data["invoice_date"].isna()
        | data["quantity"].le(0)
        | data["unit_price"].le(0)
        | ~np.isfinite(data["quantity"])
        | ~np.isfinite(data["unit_price"])
    )

    valid = ~(missing_customer | cancellation | invalid_value)
    purchases = data.loc[valid].copy()
    purchases["revenue"] = purchases["quantity"] * purchases["unit_price"]
    purchases["purchase_date"] = purchases["invoice_date"].dt.normalize()

    purchases["category_proxy"] = (
        purchases["description"]
        .str.extract(r"^([A-Za-z]+)", expand=False)
        .fillna("OTHER")
        .str.upper()
    )
    purchases = purchases.sort_values("invoice_date").reset_index(drop=True)

    report = DataQualityReport(
        input_rows=input_rows,
        duplicate_rows=duplicate_rows,
        missing_customer_rows=int(missing_customer.sum()),
        cancellation_rows=int(cancellation.sum()),
        invalid_value_rows=int(invalid_value.sum()),
        output_purchase_rows=len(purchases),
        output_customer_count=purchases["customer_id"].nunique(),
        min_date=str(purchases["invoice_date"].min()),
        max_date=str(purchases["invoice_date"].max()),
    )
    return purchases, report
