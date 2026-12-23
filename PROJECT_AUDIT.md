# Federated Learning Research Project Audit

## Scope and evidence

This audit covers the repository as supplied: one executed Jupyter notebook, the OULAD dataset directory, a final research report PDF, and an equations paper DOCX. There are no standalone Python source modules, Streamlit application, test suite, dependency manifest, or checked-in exported result tables/graphs. The notebook has 57 cells, including 27 executed code cells and saved outputs. Dataset files are CSVs plus `OULAD.names`.

Evidence was cross-checked between the notebook source and stored outputs, the report PDF, the equations DOCX, and the OULAD data dictionary. The report and notebook agree on the headline experiment settings and results. No experiment was run as part of this audit.

## Existing project architecture

```text
Repository root
├── OULAD_Federated_Learning_Executed.ipynb  # end-to-end data/model/experiment/report workflow
├── OULAD_Federated_Learning_Final_Report.pdf # methods, results, interpretation, limitations
├── Federated_Learning_OULAD_IEEE_Paper_Equations.docx # paper/equation source
└── open+university+learning+analytics+dataset/
    ├── assessments.csv
    ├── courses.csv
    ├── studentAssessment.csv
    ├── studentInfo.csv
    ├── studentRegistration.csv
    ├── studentVle.csv
    ├── vle.csv
    └── OULAD.names
```

The notebook is the only executable source of truth. It performs dataset loading, feature construction, splitting, centralized baselines, simulated federated training, experiments, evaluation, plots, and CSV export in one stateful sequential workflow. It includes Colab upload/extraction logic, but the supplied local repository already contains extracted CSVs. Notebook execution has outputs from `/mnt/data` paths; those runtime paths and exported `oulad_fl_outputs`/ZIP are not present in the repository.

## Dataset and target

OULAD contains linked student, course, assessment, registration, and VLE event tables. The supplied `OULAD.names` describes seven modules, 22 module presentations, 32,953 student-module records, and over 10 million VLE log rows. The notebook reports `studentInfo.csv` as 32,593 rows by 12 columns and the final modeling table as 32,593 by 26. The target is `final_result`; its observed labels and counts are Distinction (3,024), Fail (7,052), Pass (12,361), and Withdrawn (10,156). The notebook derives class order with `LabelEncoder`, so encoded class IDs follow alphabetical order: Distinction, Fail, Pass, Withdrawn.

Dataset files and observed schemas:

| File | Observed columns | Use in notebook |
|---|---|---|
| `studentInfo.csv` | `code_module`, `code_presentation`, `id_student`, profile fields, `final_result` | modeling row and target |
| `studentRegistration.csv` | module/presentation/student keys, registration/unregistration dates | registration timing and withdrawal indicator |
| `studentAssessment.csv` | assessment ID, student ID, submission day, banked flag, score | student assessment aggregates |
| `assessments.csv` | module/presentation, assessment ID/type/date/weight | assessment metadata join |
| `studentVle.csv` | module/presentation/student/site/date/clicks | chunked engagement aggregates |
| `vle.csv` | site/module/presentation/activity type/week bounds | supplied but not used by current feature pipeline |
| `courses.csv` | module/presentation/module length | supplied but not used by current feature pipeline |

The prediction unit is a student in a module presentation, joined on `(code_module, code_presentation, id_student)`. `id_student` is excluded from predictive columns and used for grouped train/validation/test splits. GroupShuffleSplit with fixed seeds yields 19,584 train, 6,538 validation, and 6,471 test records (approximately 60/20/20). Categorical features are one-hot encoded; nonfinite values are replaced with missing values; median imputation and StandardScaler are fit on training data and applied to validation/test. The report and notebook note that features include full-presentation assessment and VLE activity, so this is retrospective classification, not a fixed-time early-warning task.

## Preprocessing and feature engineering

The notebook builds features as follows:

- Registration: numeric `date_registration`, `date_unregistration`, and `was_unregistered` indicator.
- Assessments: join studentAssessment to assessments by `id_assessment`; compute score mean/std/min/max/count, mean submission day, and mean submission delay grouped by student-module-presentation.
- VLE: read `studentVle.csv` in chunks of 500,000; compute clicks sum, event-row count, latest activity day, and chunk-level unique-site count; aggregate chunk summaries by student-module-presentation.
- Merge these aggregates into studentInfo, remove rows without `final_result`, one-hot encode predictors, and fit train-only imputation/scaling.

Known feature concern: `unique_sites_approx` sums per-chunk distinct site counts, which may count the same site more than once if it appears in separate chunks. The report explicitly identifies this as approximate. `is_banked`, assessment weights/type, `vle.csv` activity type, and course length are available but not incorporated into the current model features. Full-period activity also risks target-time leakage for early-warning interpretations; the current report appropriately limits the claim to retrospective prediction.

## Centralized models

- Logistic Regression: scikit-learn `LogisticRegression(max_iter=1500, class_weight="balanced", random_state=42)` trained on pooled training data.
- Random Forest: `RandomForestClassifier(n_estimators=250, min_samples_leaf=2, class_weight="balanced_subsample", random_state=42, n_jobs=-1)` on pooled training data.

Stored test outputs report Logistic Regression accuracy 0.8062, balanced accuracy 0.8150, macro-F1 0.7750, OVR macro ROC-AUC 0.9561; Random Forest accuracy 0.8676, balanced accuracy 0.8007, macro-F1 0.8159, OVR macro ROC-AUC 0.9669. These are notebook/report-stored results, not newly reproduced in this audit.

## Federated implementation and algorithms

The federated model is a NumPy multiclass softmax linear classifier, not either centralized estimator. `softmax` stabilizes exponentiation; `add_bias` adds an intercept; `local_train` runs full-batch gradient updates with feature-weight L2 regularization (1e-4; excludes bias). `fed_train` initializes global weights to zero, selects active simulated clients each round, locally trains from a copy of global weights, optionally quantizes deltas, aggregates client deltas weighted by each client's original sample count, and records validation macro-F1 and active-client count. `predict_federated` returns class probabilities.

- FedAvg: local gradient descent followed by sample-count-weighted averaging of client model deltas.
- FedProx: adds `mu * (W - global_W)` to the local gradient, with `mu=0.06` in the main run.
- The main federated model is linear and does not use class-balanced weighting. The report notes the weak Distinction-class recall (0.03) as a limitation.
- The report describes the clients as software partitions of one public dataset, not separate institutions. No formal privacy guarantee follows from this simulation.

## Partitioning and experiment configuration verification

| Setting | Notebook source / execution | Research report | Audit finding |
|---|---|---|---|
| Clients | `N_CLIENTS = 3` | 3 simulated clients | Matches |
| Communication rounds | main `fed_train(... rounds=35 ...)` | 35 | Matches |
| Local epochs | `local_epochs=2`; `local_train` default 2 | 2 per round | Matches |
| Dirichlet alpha | main Non-IID clients use `alpha=0.3` | α=0.3 | Matches |
| FedProx mu | function default and calls `mu=0.06` | μ=0.06 | Matches |
| Learning rate | `lr=0.05` | 0.05 | Matches |
| Seed | `SEED=42`; robustness runs derive some seeded values | 42 | Matches stated single-seed limitation |

`make_iid_clients` distributes each class across clients in near-equal counts. `make_dirichlet_clients` samples class-wise client proportions using a Dirichlet distribution, then assigns class indices according to integer counts. `describe_clients` provides per-client sample/class counts. α severity is also evaluated at 0.1, 1.0, and 3.0.

Main comparison runs FedAvg and FedProx for IID and Non-IID partitions. Additional experiments cover FedProx Non-IID dropout rates 0%, 20%, and 40% with a minimum of two active clients; uncompressed float32 versus symmetric per-update int8 quantization; and Dirichlet alpha severity. Dropout is availability simulation, not secure-aggregation recovery. Compression byte counts measure client update payload and exclude downlink, headers, encryption, and other network framing. Neither differential privacy nor cryptographic secure aggregation is implemented.

## Metrics and stored artifacts

`evaluate_model` computes accuracy, balanced accuracy, macro precision, macro recall, macro-F1, and multiclass macro OVR ROC-AUC (NaN on failure). `show_report` renders sklearn class reports and confusion matrices. The notebook also builds convergence, class distribution, feature correlation/boxplots, architecture, client-distribution, model-comparison, ROC/PR, confusion matrix, dropout, compression, alpha-severity, and Random Forest feature-importance visualizations.

Stored results include centralized and federated comparison, per-class report, client partition tables, dropout, compression, and alpha-severity results. The report gives, for example, FedAvg/FedProx IID accuracy 0.8220 and macro-F1 0.6590; Non-IID α=0.3 accuracy 0.8214 and macro-F1 0.6557. Int8 payload is reported as 30,660 bytes versus 120,960 bytes float32 (74.65% reduction); these are source-reported figures. The notebook exports six CSV tables to `oulad_fl_outputs` and can zip the directory. Export code executes in the stored notebook, but these output files and figures are absent from the current repository. Figures appear embedded in notebook output rather than as standalone image files.

## Reusable modules and functions

There are no importable project modules yet. The following notebook functions/logic are reusable candidates for extraction into stable modules without changing their behavior or research methodology:

| Candidate module | Existing functions/logic |
|---|---|
| `data_loader` | OULAD file loading and key-based table merges |
| `preprocessing` | registration/assessment/VLE aggregation; grouped split; one-hot encoding; train-only imputation/scaling |
| `partitioning` | `make_iid_clients`, `make_dirichlet_clients`, `describe_clients` |
| `models/centralized` | centralized Logistic Regression and Random Forest construction/training |
| `models/federated` | `softmax`, `add_bias`, `local_train`, `fed_train`, `predict_federated` |
| `evaluation` | `evaluate_model`, `show_report`, class reports/confusion matrices |
| `experiments` | configuration sets and orchestration for baseline, dropout, compression, alpha sweeps |
| `exports` | CSV table export and optional ZIP packaging |

Reusing saved results must not be confused with rerunning an experiment. A dashboard should distinguish notebook-stored artifacts from newly executed runs and capture provenance/configuration for each.

## Missing components and integration challenges

- No dashboard, service/API boundary, reusable Python package, run registry, experiment configuration schema, test suite, `requirements.txt`/`pyproject.toml`, or reproducible CLI exists.
- Notebook global state, sequential cell dependencies, notebook display output, Colab-specific loading, and hard-coded paths need an adapter or careful modularization.
- Large `studentVle.csv` (about 453 MB) requires chunking and careful Streamlit caching/memory use; model runs may block the UI and need progress/status handling.
- Data preparation is not separated from experiment training. The dashboard must reuse fitted preprocessing artifacts for fair model comparisons and guard against train/test leakage.
- FedAvg/FedProx currently yield identical rounded metrics under the selected settings; do not imply a demonstrated performance benefit without additional approved experiments.
- One seed and one dataset source limit uncertainty claims. The dashboard should present existing results as recorded outputs and avoid making unsupported conclusions.
- There are no standalone result files to load directly; saved notebook outputs can seed a curated, clearly labeled baseline view, but the app will need an explicit artifact export/import path.
- Client simulation must be visibly identified as partitioning one dataset; no real network traffic, privacy accounting, secure aggregation, or model encryption is present.
- Paths, dataset presence, data schema validation, execution time, and output persistence need design before experiment execution is exposed through a UI.

## Recommended dashboard architecture

Keep the research notebook as the initial methodology reference. Build the future application as a thin Streamlit presentation layer over isolated Python services:

```text
Streamlit pages (Overview | Results | Run | Compare | Clients | Reports)
        ↓
UI state and validated experiment configuration
        ↓
Application services (load artifacts | prepare data | run experiment | compare | export)
        ↓
Reusable research modules (preprocessing | partitioning | models | metrics)
        ↓
OULAD CSVs + versioned run artifacts (config, metrics, histories, plots, metadata)
```

Use Pandas/NumPy/scikit-learn for the established pipeline and Plotly for interactive visualizations. Keep run configuration and outputs in explicit records (including seed, split sizes, target/classes, client partition, algorithm, rounds, local epochs, alpha/mu, dropout/compression, timestamp, and data fingerprint). Add a result adapter for existing notebook outputs and label their provenance. Avoid silently altering the methodology when extracting functions.

## Audit conclusion

The stated research configuration is confirmed by both the notebook and final report: 3 simulated clients, 35 communication rounds, 2 local epochs, Dirichlet α=0.3, and FedProx μ=0.06. The repository has a substantive executed research workflow and result outputs embedded in the notebook/report, but no dashboard-ready application or standalone artifact package. Dashboard implementation should begin only after approval of this audit and development plan.
