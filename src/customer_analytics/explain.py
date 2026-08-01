"""Optional SHAP explainability for the selected production pipeline."""

from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "customer-analytics-mpl"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

LOGGER = logging.getLogger(__name__)


def save_shap_summary(
    pipeline: object,
    features: pd.DataFrame,
    output_path: str | Path,
    seed: int = 42,
    max_rows: int = 500,
) -> bool:
    """Save a SHAP beeswarm when the optional dependency supports the model."""
    try:
        import shap
    except ImportError:
        LOGGER.warning("shap is not installed; SHAP summary was skipped")
        return False
    sample = features.sample(min(max_rows, len(features)), random_state=seed)
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]
    transformed = preprocessor.transform(sample)
    names = preprocessor.get_feature_names_out()
    try:
        background = transformed[: min(100, len(transformed))]
        explainer = shap.Explainer(classifier, background, feature_names=names)
        values = explainer(transformed)
        if values.values.ndim == 3:
            values = values[:, :, 1]
        shap.plots.beeswarm(values, max_display=20, show=False)
        plt.gcf().set_size_inches(10, 7)
        plt.tight_layout()
        plt.savefig(output_path, dpi=180, bbox_inches="tight")
        plt.close()
        return True
    except Exception:
        LOGGER.exception(
            "SHAP could not explain the selected model; permutation importance remains available"
        )
        return False
