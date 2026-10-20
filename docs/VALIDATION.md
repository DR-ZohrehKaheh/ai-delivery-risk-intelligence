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

## CSV export

Batch downloads escape formula-like text values and column headers for spreadsheet safety while preserving numeric scores. Tests check escaping, numeric values and preservation of the input frame.

## Continuous integration and archive

[GitHub Actions](https://github.com/DR-ZohrehKaheh/ai-delivery-risk-intelligence/actions/workflows/tests.yml) runs the dataset-independent tests. Historical training and notebook analyses require separately obtained Olist data.

The release tag and Zenodo DOI identify the archived snapshot. Cite the commit used for work based on `main`; see [archive provenance](ARCHIVING.md).
