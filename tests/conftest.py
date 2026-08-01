"""Shared deterministic fixtures."""

from __future__ import annotations

import pandas as pd
import pytest

from customer_analytics.preprocessing import clean_transactions


@pytest.fixture
def raw_transactions() -> pd.DataFrame:
    rows = []
    invoice = 1000
    for customer in ("A", "B", "C", "D", "E", "F"):
        for date in pd.date_range("2010-01-01", "2011-11-01", freq="35D"):
            if customer in {"E", "F"} and date > pd.Timestamp("2011-03-01"):
                continue
            invoice += 1
            rows.append(
                {
                    "invoice_id": str(invoice),
                    "stock_code": "SKU1" if invoice % 2 else "SKU2",
                    "description": "GIFT BOX",
                    "quantity": 2,
                    "invoice_date": date,
                    "unit_price": 5.0,
                    "customer_id": customer,
                    "country": "United Kingdom",
                }
            )
    return pd.DataFrame(rows)


@pytest.fixture
def transactions(raw_transactions: pd.DataFrame) -> pd.DataFrame:
    return clean_transactions(raw_transactions)[0]
