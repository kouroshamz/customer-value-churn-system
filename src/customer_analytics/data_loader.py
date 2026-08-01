"""Data access and schema validation for UCI Online Retail datasets."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

LOGGER = logging.getLogger(__name__)

CANONICAL_COLUMNS = {
    "invoiceno": "invoice_id",
    "invoice": "invoice_id",
    "stockcode": "stock_code",
    "description": "description",
    "quantity": "quantity",
    "invoicedate": "invoice_date",
    "price": "unit_price",
    "unitprice": "unit_price",
    "customerid": "customer_id",
    "customerid.": "customer_id",
    "country": "country",
}
REQUIRED_COLUMNS = {
    "invoice_id",
    "stock_code",
    "quantity",
    "invoice_date",
    "unit_price",
    "customer_id",
    "country",
}


def _normalise_name(column: object) -> str:
    return "".join(
        character for character in str(column).lower() if character.isalnum() or character == "."
    )


def canonicalise_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Map naming variations from Online Retail and Online Retail II."""
    renamed = {
        column: CANONICAL_COLUMNS.get(_normalise_name(column), _normalise_name(column))
        for column in frame.columns
    }
    result = frame.rename(columns=renamed)
    missing = REQUIRED_COLUMNS.difference(result.columns)
    if missing:
        raise ValueError(f"Transaction data is missing required columns: {sorted(missing)}")
    if "description" not in result:
        result["description"] = "UNKNOWN"
    return result


def load_transactions(path: str | Path) -> pd.DataFrame:
    """Load transactions from parquet, CSV, or every workbook sheet."""
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(
            f"Dataset not found at {source}. Run `python scripts/download_data.py` first."
        )
    LOGGER.info("Loading transaction data from %s", source)
    suffix = source.suffix.lower()
    if suffix == ".parquet":
        frame = pd.read_parquet(source)
    elif suffix == ".csv":
        frame = pd.read_csv(source)
    elif suffix in {".xlsx", ".xls"}:
        workbook = pd.read_excel(source, sheet_name=None)
        frames = []
        for sheet, sheet_frame in workbook.items():
            copy = sheet_frame.copy()
            copy["source_sheet"] = sheet
            frames.append(copy)
        frame = pd.concat(frames, ignore_index=True)
    else:
        raise ValueError(f"Unsupported input format: {source.suffix}")
    LOGGER.info("Loaded %s rows", f"{len(frame):,}")
    return canonicalise_columns(frame)
