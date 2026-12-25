# Validation record

Verification date: **17 October 2026**.

## Tested scope

- A fresh Python 3.12 environment installed the dependencies pinned in `requirements.txt`.
- All **six dataset-independent tests** passed, including spreadsheet-safe CSV export checks.
- Training completed on separately obtained Olist orders, customers and order items.
- All code cells in the four notebooks executed sequentially in an isolated namespace per notebook, including the 1,000-resample bootstrap calculation.
- Streamlit's application test harness loaded the regenerated model and completed a single-order assessment.

The published verification covers local execution. Production-readiness assessment, Jupyter frontend interactions and browser-based batch-upload testing are outside this documented verification scope. Raw CSVs, model binaries and local logs are excluded from the repository.

## Metrics by run

The October verification used 30,621 training observations and 20,623 validation observations. The README and archived release report the historical development run.

| Run | Validation ROC-AUC | Validation average precision | Validation Brier score | Retrospective-test ROC-AUC |
| --- | ---: | ---: | ---: | ---: |
| Historical development | 0.6377 | 0.2031 | 0.1170 | 0.6917 |
| 17 October 2026 verification | 0.6362 | 0.1992 | 0.1171 | 0.6903 |

The run-to-run variation has not been attributed to a specific cause; exact metric reproduction is not established. Interpret each result with its recorded run and software version.

## Repeatability check

From the repository root, install the pinned packages, provide the three input CSVs as described in the README and run [the check](../tools/check_repeatability.py).

```bash
python tools/check_repeatability.py --compare-threads
```

The check fits the original uncalibrated XGBoost pipeline twice in one process. It compares all validation and test scores in row order, prints their SHA-256 digests and writes no orders or models. The optional final fit changes only the classifier’s worker count. It does not choose a model on the test set.

On 25 December 2026, both default fits returned identical score vectors on Windows x64 with Python 3.12.14, XGBoost 3.4.1, scikit-learn 1.9.1, pandas 3.0.6, NumPy 2.5.3 and SciPy 1.18.1. The process used `OMP_NUM_THREADS=2` and `OPENBLAS_NUM_THREADS=1`. There were 30,621 training, 20,623 validation and 12,507 retrospective test orders, including 601 late test deliveries.

| Classifier setting | Validation ROC-AUC | Test ROC-AUC | Test average precision | Test Brier score |
| --- | ---: | ---: | ---: | ---: |
| Default, four workers (both fits) | 0.634481 | 0.697465 | 0.089043 | 0.044847 |
| Sensitivity check, one worker | 0.641442 | 0.695031 | 0.087168 | 0.044916 |

The worker setting affected this run. The available records do not isolate the cause of the earlier difference between 0.6917 and 0.6903. To compare runs, keep input order fixed and record the commit, input file checksums, operating system, package versions, thread settings and score digests. The historical metrics and their uncertainty intervals still refer to the original development run.

## CSV export

Batch downloads escape formula-like text values and column headers for spreadsheet safety while preserving numeric scores. Tests check escaping, numeric values and preservation of the input frame.

## Continuous integration and archive

[GitHub Actions](https://github.com/DR-ZohrehKaheh/ai-delivery-risk-intelligence/actions/workflows/tests.yml) runs the dataset-independent tests. Historical training and notebook analyses require separately obtained Olist data.

The release tag and Zenodo DOI identify the archived snapshot. Cite the commit used for work based on `main`; see [archive provenance](ARCHIVING.md).
