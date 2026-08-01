from __future__ import annotations

import pandas as pd

from customer_analytics.models import temporal_cv_splits


def test_temporal_cv_never_trains_on_validation_or_future_dates() -> None:
    dates = pd.Series(pd.to_datetime(["2020-01-01"] * 3 + ["2020-02-01"] * 3 + ["2020-03-01"] * 3))
    for train_indices, validation_indices in temporal_cv_splits(dates):
        assert dates.iloc[train_indices].max() < dates.iloc[validation_indices].min()
