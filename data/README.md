# Data contract

`data/raw/online_retail_II.xlsx` is downloaded from UCI and is not committed. The pipeline expects
invoice ID, stock code, description, quantity, invoice timestamp, unit price, customer ID, and
country; naming differences between Online Retail and Online Retail II are canonicalised.

Cleaning retains positive, non-cancelled lines with a known customer, positive quantity/price, and
valid timestamp. Duplicate lines are removed. The counts of duplicates, missing customer IDs,
cancellations, invalid values, date range, and retained customers are recorded in
`reports/data_quality.json`.

Generated parquet files are deterministic intermediates and are gitignored to keep the repository
small. Run `make download && make features` to recreate them.
