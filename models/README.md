# Model artifacts

`churn_model.joblib` contains the fitted preprocessing graph, churn classifier, future-value
regressor, feature list, selected model name, and locked threshold. `model_metadata.json` captures
the corresponding configuration-independent governance metadata. Binary artifacts are gitignored
and reproducible from the public source data.

Never load untrusted joblib files: Python pickle-compatible formats can execute code.
