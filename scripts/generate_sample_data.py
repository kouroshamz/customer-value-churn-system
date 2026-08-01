"""Generate a deterministic Online Retail-schema dataset for smoke tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def generate(seed: int = 42, customers: int = 600) -> pd.DataFrame:
    """Simulate heterogeneous repeat-purchase behavior over two years."""
    rng = np.random.default_rng(seed)
    rows = []
    start = pd.Timestamp("2009-12-01")
    end = pd.Timestamp("2011-12-10")
    countries = ["United Kingdom", "France", "Germany", "Netherlands", "Spain"]
    products = [f"SKU{number:04d}" for number in range(1, 151)]
    descriptions = ["GIFT BOX", "CANDLE HOLDER", "VINTAGE CARD", "TEA SET", "DECORATION"]
    invoice = 100000
    for customer in range(12000, 12000 + customers):
        activity = rng.gamma(2.0, 0.025)
        value_scale = rng.lognormal(2.6, 0.7)
        acquisition = start + pd.Timedelta(days=int(rng.integers(0, 250)))
        customer_end = end - pd.Timedelta(days=int(rng.exponential(80)))
        current = acquisition
        while current < customer_end:
            current += pd.Timedelta(days=max(1, int(rng.exponential(1 / activity))))
            if current >= customer_end:
                break
            invoice += 1
            for _ in range(int(rng.integers(1, 6))):
                product_index = int(rng.integers(0, len(products)))
                rows.append(
                    {
                        "Invoice": str(invoice),
                        "StockCode": products[product_index],
                        "Description": descriptions[product_index % len(descriptions)],
                        "Quantity": int(rng.integers(1, 8)),
                        "InvoiceDate": current + pd.Timedelta(hours=int(rng.integers(8, 20))),
                        "Price": round(max(0.25, rng.lognormal(np.log(value_scale / 5), 0.5)), 2),
                        "Customer ID": customer,
                        "Country": rng.choice(countries, p=[0.82, 0.05, 0.06, 0.03, 0.04]),
                    }
                )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    output = Path("data/raw/online_retail_II.xlsx")
    output.parent.mkdir(parents=True, exist_ok=True)
    frame = generate()
    with pd.ExcelWriter(output) as writer:
        frame.loc[frame["InvoiceDate"].lt("2010-12-01")].to_excel(
            writer, sheet_name="Year 2009-2010", index=False
        )
        frame.loc[frame["InvoiceDate"].ge("2010-12-01")].to_excel(
            writer, sheet_name="Year 2010-2011", index=False
        )
    print(f"Wrote {len(frame):,} synthetic rows to {output}")
