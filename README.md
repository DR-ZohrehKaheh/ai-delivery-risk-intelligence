# E-commerce Delivery Risk Ranking

Which orders should a team review first when it can examine only a fraction of them? This project uses purchase-time information to rank orders by the risk of missing the estimated delivery date. It combines an XGBoost model with a local Streamlit dashboard for individual orders and CSV batches.

[![Python unit tests](https://github.com/DR-ZohrehKaheh/ai-delivery-risk-intelligence/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/DR-ZohrehKaheh/ai-delivery-risk-intelligence/actions/workflows/tests.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23324488.svg)](https://doi.org/10.5281/zenodo.23324488)

[Dr Zohreh Kaheh](https://github.com/DR-ZohrehKaheh) · [Evaluation](#results-recorded-in-development) · [Run locally](#run-locally) · [Validation record](docs/VALIDATION.md) · [Citation](#citation-and-doi)

In the historical test sample, **8.71%** of the highest-scoring tenth of orders arrived late, compared with **4.81%** across all 12,507 orders. The sample includes only orders with confirmed delivery dates. Calibration changed across time periods. Use the scores to compare orders within a batch. Their accuracy as individual probabilities in live operations remains unverified.

## Dashboard preview

The highest-scoring **10% of orders contained 18.1% of all late deliveries** in the [historical test](artifacts/test_results.csv). This is recall at a review capacity of 10%. It does not measure delays prevented by intervention.

![Batch review dashboard showing three priority orders from 30 synthetic rows](docs/batch-preview.svg)

[Inspect this batch](docs/README.md) · [Download the synthetic input](docs/synthetic-orders.csv)

The chart summarises output from the current scoring workflow on synthetic inputs. The historical evaluation above used a separate sample.

The [earlier development screenshots](docs/README.md) show how to score a single order, rank a batch and inspect the distribution of scores. The batch example contains 30 synthetic orders.

## What it does

- Constructs order-level features from purchases, customers, and line items.
- Compares baseline, logistic regression, random forest, and XGBoost approaches.
- Uses chronological training, calibration, validation, and retrospective test cohorts, with outcome-availability checks.
- Measures discrimination, average precision, Brier score, and top-10% review prioritization.
- Examines calibration instability and approximate bootstrap uncertainty of *performance metrics*.
- Offers a Streamlit dashboard for single-order scoring, CSV batch processing, adjustable review capacity, ranked output, and a risk-score histogram.
- Supports independent model training and automated tests.

## Pipeline at a glance

```text
Kaggle Olist CSVs (download separately)
    └─ Order-level joins and purchase-time features
          └─ Chronological training + validation
                └─ XGBoost pipeline → local joblib model
                      └─ Streamlit single-order and CSV batch scoring

Separate retrospective analyses:
  Calibration diagnostics · Test evaluation · Bootstrap performance intervals
```

Train the model from the separately downloaded Olist data before launching the dashboard.

## Data and ethics

Dataset: [Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce), with transactions from 2016–2018. The source identifies its license as **CC BY-NC-SA 4.0**. Download from Kaggle; raw CSV files are not redistributed here. Check licensing before commercial use.

The target is **late delivery among confirmed delivered orders**. Canceled, unresolved, or missing-delivery-date orders are excluded; these historical results must not be generalized to all placed orders. Records near the end of the extract may be right-censored, and filtering observed deliveries introduces possible selection bias.

## Results recorded in development

Validation: **20,623** confirmed delivered orders; **12.86%** observed late deliveries.

| Model | ROC-AUC | Average precision | Brier score |
|---|---:|---:|---:|
| Dummy | 0.5000 | 0.1286 | 0.1205 |
| Logistic regression | 0.5745 | 0.1638 | 0.1165 |
| Random forest | 0.6259 | 0.1938 | 0.1193 |
| XGBoost | **0.6377** | **0.2031** | 0.1170 |

Retrospective test: **12,507** confirmed delivered orders; **4.81%** observed late deliveries.

| Model | ROC-AUC | Average precision | Brier | Precision@10% | Lift@10% |
|---|---:|---:|---:|---:|---:|
| Original XGBoost | 0.6917 | 0.0854 | **0.0449** | 0.0871 | 1.8132 |
| Sigmoid-calibrated XGBoost | 0.6917 | 0.0854 | 0.0478 | 0.0871 | 1.8132 |

Sigmoid calibration reduced the Brier score on the validation period. In the later test period it increased the Brier score from 0.0449 to 0.0478. Precision in the highest-scoring tenth stayed at 8.71%.

Approximate 95% order-level percentile-bootstrap intervals (1,000 resamples on the retrospective test):

| Metric | Estimate | 95% interval |
|---|---:|---:|
| ROC-AUC | 0.6917 | 0.6720–0.7117 |
| Average precision | 0.0854 | 0.0764–0.0970 |
| Brier score | 0.0449 | 0.0416–0.0482 |
| Precision@10% | 0.0871 | 0.0719–0.1031 |

The published intervals quantify order-level sampling variability of performance metrics. Future distribution shift, seller clustering, model-training variability and individual-prediction uncertainty are outside this interval analysis. Validation and test results have been viewed during development, so this is not a new untouched holdout estimate.

## Run locally

These commands use PowerShell on Windows and Python 3.12. Download the Olist data from Kaggle, then place the following CSV files under `data/raw/`: `olist_orders_dataset.csv`, `olist_customers_dataset.csv`, and `olist_order_items_dataset.csv`.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe src/train.py
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The training script regenerates `artifacts/xgboost_reproduced.joblib`. Serialized models are deliberately excluded from this repository: **never unpickle untrusted model files**. Versions and results can vary slightly across environments.

### Batch CSV schema

```text
number_of_items,total_price,total_freight,number_of_sellers,number_of_products,promised_days,customer_state,purchase_month,purchase_weekday,purchase_hour
```

- Brazilian customer state code, price and freight in BRL.
- Weekday: Monday=0, Sunday=6; hour: 0–23.
- Downloaded batch results escape formula-like text cells and headers for spreadsheet safety; model scores are unchanged.
- Review priority means highest model scores in the *uploaded batch*, not verified benefit from an intervention.

## Project organization

- `app.py`: Streamlit local dashboard and batch assessment
- `src/train.py`: feature construction, temporal cohort selection, XGBoost training
- `src/input_validation.py`: validated batch input schema
- `tests/test_model.py`: dataset-independent unit tests
- `01_ml_environment_test.ipynb` to `04_temporal_validation.ipynb`: exploratory notebooks and research diagnostics
- `artifacts/`: aggregate test results, bootstrap confidence-interval summaries and methodology metadata (full bootstrap resamples are not published)
- `data/README.md`: dataset acquisition instructions
- `.github/workflows/tests.yml`: GitHub Actions tests

The independent training script reproduces training and validation only; calibration, retrospective test and bootstrap research were executed separately in the historical notebook. Excluded datasets and saved joblib files are **not** required to run the dataset-independent unit tests.

## Current verification

The [validation record](docs/VALIDATION.md) covers six unit tests, notebook execution, training and single-order scoring. The development run reported above yielded a test ROC-AUC of 0.6917. A later run yielded 0.6903. A [repeatability check](docs/VALIDATION.md#repeatability-check) reproduced the same scores across two fits in one environment. Changing the worker count affected scores in that check. The cause of the earlier difference remains unresolved. The tests run without the raw Olist data, while reproducing the model requires all three CSV files.

## Citation and DOI

Cite [version 0.1.0 on Zenodo](https://doi.org/10.5281/zenodo.23324488) for the archived results. The [GitHub release](https://github.com/DR-ZohrehKaheh/ai-delivery-risk-intelligence/releases/tag/v0.1.0) points to commit `da5ce57`. For later changes, include the commit you used.

[Software citation](CITATION.cff) · [BibTeX](CITATION.bib) · [All versions](https://doi.org/10.5281/zenodo.23324487) · [Archive checksums](docs/ARCHIVING.md)

## Permissions for source code

Copyright © 2026 Zohreh Kaheh. The code is available for technical review and scholarly citation. No general software reuse licence is granted. See [RIGHTS.md](RIGHTS.md) for permissions. The [Olist dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) has separate terms and requires its own attribution.

## Documentation

- [Scikit-learn: common pitfalls](https://scikit-learn.org/stable/common_pitfalls.html)
- [Scikit-learn: calibration](https://scikit-learn.org/stable/modules/calibration.html)
- [Scikit-learn: model persistence](https://scikit-learn.org/stable/model_persistence.html)
- [XGBoost](https://xgboost.readthedocs.io/en/stable/)
- [Streamlit](https://docs.streamlit.io/)

