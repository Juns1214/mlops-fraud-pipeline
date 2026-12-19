# 9. Glossary

Plain-English meaning of the terms used in this project.

| Term | Meaning in this project |
|---|---|
| **MLOps** | Practices and tools for running machine learning reliably after the notebook stage: versioning, testing, tracking, automation, monitoring and retraining |
| **Pipeline / stage** | The workflow split into steps (validate, ingest, train, …) that run in a fixed order, each with defined inputs and outputs |
| **DVC** | Data Version Control. Here: runs the pipeline (`dvc repro`) and records hashes of data and outputs in `dvc.lock`, so it knows what changed |
| **MLflow** | Records every experiment run (settings, results, files, model) and keeps the **Model Registry** |
| **Model Registry / version / alias** | A catalogue of trained models. Each registration gets a version number (v1, v2, …). An alias is a label that points at one version: `champion` (in use), `challenger` (candidate), `previous-champion` (for rollback) |
| **Champion / challenger** | The model currently in use / a newly trained model that must prove it is better before replacing it |
| **Promotion gate** | The checks a challenger must pass: at least as good as the champion on unseen recent data, and no large loss on older data |
| **Rollback** | Switching back to the previous model if a new one causes problems |
| **Pandera** | Python library that checks a table against rules (columns, types, ranges, nulls) |
| **Schema** | The written-down rules a dataset must follow |
| **Quarantine** | A batch that fails validation is set aside and not scored |
| **Time-based split** | Data ordered by time: train on the earliest, validate on the next, test on the latest. Copies real use, where the future is unknown |
| **Production batch** | A later slice of data treated as "new transactions arriving" |
| **Scenario batch (`scn_`)** | A copy of a real batch changed on purpose to test one monitoring rule |
| **Class imbalance** | Fraud is very rare (0.17%), so a model can look accurate while catching nothing |
| **Precision** | Of the transactions flagged, the share that really are fraud (low precision = many false alarms) |
| **Recall** | Of all frauds, the share the model catches (low recall = many missed frauds) |
| **F1** | A single score combining precision and recall |
| **PR-AUC (average precision)** | Overall quality of the precision–recall trade-off across all thresholds; the main metric for rare fraud. A random model scores about the fraud rate |
| **ROC-AUC** | How well the model ranks fraud above legitimate transactions; can look very good on imbalanced data, so it is reported but not relied on |
| **Confusion matrix** | Counts of true positives, false positives, false negatives and true negatives at one threshold |
| **FPR / FNR** | False-positive rate (legitimate transactions wrongly flagged) / false-negative rate (frauds missed) |
| **Threshold** | The fraud score above which a transaction is sent for review. Ours is 0.16, chosen by cost |
| **Business cost** | Our estimate: amount of fraud missed + €5 for every alert reviewed |
| **Class weight (`scale_pos_weight`)** | Makes each fraud example count more during training. Ours: ×10 ("mild") |
| **Undersampling / SMOTE** | Rebalancing the training data by removing normal rows / creating synthetic fraud rows |
| **Bootstrap confidence interval** | A range showing how much a metric could vary by chance, from resampling the batch many times |
| **Drift** | A change over time in the data or in the relationship the model learned |
| **Feature (covariate) drift** | The inputs' distribution changes (e.g. amounts get larger) |
| **Concept drift** | The relationship between inputs and fraud changes (e.g. fraudsters behave more like normal customers); often only visible from labels |
| **Prediction drift** | The distribution of the model's scores changes |
| **Target drift** | The fraud rate changes |
| **PSI** | Population Stability Index: how much a variable's distribution moved between a reference and a new batch. We count PSI > 0.2 as drifted |
| **KS test** | Kolmogorov–Smirnov test of whether two distributions differ; too sensitive with ~25,000 rows, so reported only |
| **Drift reference** | The data a batch is compared with. Ours: the validation slice |
| **Evidently** | Tool that produces visual HTML drift reports |
| **SHAP** | Method that explains how much each feature pushed a prediction up or down |
| **Retraining trigger** | The rules that decide OK / DRIFT_WARNING / PERFORMANCE_ALERT / RETRAIN / QUARANTINE |
| **Label delay** | Real fraud labels (chargebacks) arrive days or weeks later; we assume they arrive with each batch |
| **CI (GitHub Actions)** | Automatic checks on every push: tests, full rerun, Docker build |
| **Scheduled monitoring** | A GitHub Actions run every Monday that rebuilds the pipeline and publishes the monitoring decision |
| **Docker** | Packages the exact runtime environment so the code runs the same everywhere |
| **Run manifest** | A file recording which data, settings, code version and package versions produced the results |
| **Model card** | A short document describing a model's intended use, performance and limitations |
| **AutoML** | Tools that choose models and settings automatically – **not allowed** in this project |
