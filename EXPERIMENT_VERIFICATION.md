# FedAvg IID Smoke Run: Data and Result Verification

## Scope and source artifacts

This report inspects the saved run `20261209-033208-7193ce`. No training was rerun, and none of the saved run artifacts were modified to prepare this report. The run manifest identifies it as a newly executed dashboard run (`result_origin: new_run`) with 3 clients, 2 communication rounds, 1 local epoch, FedAvg, IID partitioning, seed 42, no dropout, and no compression.

The exact run artifacts inspected were:

- `experiment_runs/20261209-033208-7193ce/metrics.csv`
- `experiment_runs/20261209-033208-7193ce/manifest.json`
- `experiment_runs/20261209-033208-7193ce/client_indices.npz`
- `experiment_runs/20261209-033208-7193ce/client_distributions/IID.csv`
- `experiment_runs/20261209-033208-7193ce/confusion_matrix.csv`
- `experiment_runs/20261209-033208-7193ce/histories/FedAvg_IID.csv`

## OULAD files used

The manifest lists the five CSVs supplied to this run's data-loading and feature-engineering pipeline:

| File | Bytes | Role in pipeline |
|---|---:|---|
| `studentInfo.csv` | 3,462,763 | Student/module records and `final_result` target |
| `studentRegistration.csv` | 1,132,550 | Registration timing and unregistration features |
| `studentAssessment.csv` | 5,690,483 | Assessment score and submission features |
| `assessments.csv` | 8,211 | Assessment metadata joined to student assessments |
| `studentVle.csv` | 453,836,331 | Chunked VLE interaction aggregation |

`vle.csv`, `courses.csv`, and `OULAD.names` are present in the repository but are not listed as inputs to this modeling run. The feature pipeline processes `studentVle.csv` in 500,000-row chunks.

## Sample counts and split

| Split | Samples |
|---|---:|
| Training, distributed to clients | 19,584 |
| Validation | 6,538 |
| Test | 6,471 |
| Total modeling records | 32,593 |

The manifest records 71 features. The saved client-index arrays address positions in the **training** array, from 0 through 19,583; they are not source student IDs.

## Client assignments

The class ID mapping comes from `manifest.json` and the notebook-compatible label encoder order: **0 Distinction, 1 Fail, 2 Pass, 3 Withdrawn**.

| Client | Total | Distinction | Fail | Pass | Withdrawn |
|---|---:|---:|---:|---:|---:|
| 1 | 6,529 | 598 | 1,397 | 2,471 | 2,063 |
| 2 | 6,528 | 598 | 1,396 | 2,471 | 2,063 |
| 3 | 6,527 | 598 | 1,396 | 2,470 | 2,063 |
| **Total** | **19,584** | **1,794** | **4,189** | **7,412** | **6,189** |

These counts are from the saved `client_distributions/IID.csv`; its numeric class columns were mapped using the manifest class order above.

## Test-set class distribution and confusion matrix

The test class distribution is recoverable from row totals in the saved confusion matrix. Rows are actual classes and columns are predicted classes, in the same class order stated above.

| Actual \\ Predicted | Distinction | Fail | Pass | Withdrawn | Actual support |
|---|---:|---:|---:|---:|---:|
| Distinction | 0 | 3 | 588 | 0 | 591 |
| Fail | 7 | 583 | 427 | 426 | 1,443 |
| Pass | 8 | 200 | 2,264 | 10 | 2,482 |
| Withdrawn | 1 | 0 | 16 | 1,938 | 1,955 |
| **Predicted total** | **16** | **786** | **3,295** | **2,374** | **6,471** |

## Per-class test metrics

Precision, recall, and F1 below are calculated from the saved confusion matrix, using zero for a class metric when its denominator is zero. This matches the code's `zero_division=0` convention.

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Distinction | 0.000000 | 0.000000 | 0.000000 | 591 |
| Fail | 0.741730 | 0.404019 | 0.523105 | 1,443 |
| Pass | 0.687102 | 0.912168 | 0.783798 | 2,482 |
| Withdrawn | 0.816344 | 0.991304 | 0.895357 | 1,955 |

The aggregate values recomputed from the matrix match `metrics.csv` to the stored precision: accuracy 0.739452943904, balanced accuracy 0.576872839654, macro precision 0.561293918192, macro recall 0.576872839654, and macro-F1 0.550564811368. The saved metrics file reports ROC-AUC OVR **0.8893982526**; ROC-AUC cannot be recomputed from a confusion matrix alone because it requires prediction probabilities.

## Partition overlap and test-data separation

**Client overlap: none.** The three arrays in `client_indices.npz` contain 6,529, 6,528, and 6,527 positions respectively. Together they contain 19,584 entries, 19,584 unique positions, and cover the full range 0–19,583. The manifest's `partition_audit` independently records `all_training_rows_assigned_once: true`.

**Test data remained separate from client training data according to the executed code path.** `prepare_data` creates the test indices first, then forms train and validation only from the remaining train-validation indices. `run_single_federated_experiment` builds client partitions from `y_train` and passes only `X_train`/`y_train` to `fed_train`; it uses `X_test` only after federated training to produce predictions and evaluate the global model. The run artifacts do not persist the original train/test row-index lists or student IDs, so an artifact-only index intersection between test rows and client indices cannot be performed. The separation conclusion is supported by the implementation path, while the artifacts record the split sizes and client training-index coverage.

## Saved run summary

The two-round history reports active clients = 3 in both rounds and validation macro-F1 of 0.545112 after round 1 and 0.548612 after round 2. The saved global weight matrix has 72 rows (71 features plus bias) and 4 class columns. The manifest records 6,912 bytes of client update payload for this run.
