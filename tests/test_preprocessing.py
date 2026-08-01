from __future__ import annotations

import pandas as pd

from customer_analytics.preprocessing import clean_transactions


def test_cleaning_removes_returns_missing_ids_and_duplicates() -> None:
    raw = pd.DataFrame(
        [
            ["1", "A", "GIFT", 2, "2011-01-01", 3.0, 10, "UK"],
            ["1", "A", "GIFT", 2, "2011-01-01", 3.0, 10, "UK"],
            ["C2", "A", "GIFT", -1, "2011-01-02", 3.0, 10, "UK"],
            ["3", "A", "GIFT", 1, "2011-01-03", 3.0, None, "UK"],
        ],
        columns=[
            "invoice_id",
            "stock_code",
            "description",
            "quantity",
            "invoice_date",
            "unit_price",
            "customer_id",
            "country",
        ],
    )
    cleaned, report = clean_transactions(raw)
    assert len(cleaned) == 1
    assert cleaned.iloc[0]["revenue"] == 6
    assert report.duplicate_rows == 1
    assert report.cancellation_rows == 1
    assert report.missing_customer_rows == 1
