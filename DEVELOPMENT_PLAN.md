# Federated Learning Research Platform - Development Plan

## Goal

Develop a professional light-theme Streamlit research dashboard around the existing OULAD federated-learning project. Preserve the current research methodology and make provenance clear when displaying recorded results versus running new experiments.

## Guiding constraints

- Do not modify or rewrite the original notebook, report, or dataset files.
- Extract reusable logic into new modules only after approved implementation begins; preserve behavior unless a methodology change is separately authorized.
- Do not invent results. Distinguish saved notebook/report values from new runs.
- Validate dataset schema and class labels from data; do not hard-code unverified assumptions.
- Keep run configuration, data split, seed, and result artifacts traceable.
- No package installation until implementation approval and environment review.

## Recommended application structure

```text
app.py
pages/
  1_Overview.py
  2_Existing_Results.py
  3_Run_Experiment.py
  4_Model_Comparison.py
  5_Clients_and_Communication.py
  6_Reports.py
src/fl_platform/
  data_loader.py
  preprocessing.py
  partitioning.py
  models/centralized.py
  models/federated.py
  evaluation.py
  experiments.py
  artifacts.py
  config.py
```

This is a proposed target structure, not an existing architecture. Retain the original research files unchanged and place application code in new paths.

## Roadmap

### Phase 1 - Confirm foundations

1. Review and approve this repository audit and roadmap.
2. Confirm the expected local dataset location and whether the dashboard should load the checked-in OULAD CSVs or allow a configurable dataset directory.
3. Decide whether initial runs are synchronous with progress reporting or use a background job mechanism; keep initial deployment simple unless run times require otherwise.
4. Define a run artifact schema and how the app will access notebook-stored baseline results.

### Phase 2 - Establish a safe application boundary

1. Create new application files without changing research sources.
2. Add validated configuration objects for seed, split, clients, rounds, local epochs, learning rate, alpha, mu, dropout, and compression.
3. Add dataset discovery/schema checks and provenance metadata.
4. Extract or wrap current data and model functions with behavior-preserving interfaces.
5. Define artifact storage for configs, metrics, round histories, client distributions, and report-ready tables.

### Phase 3 - Existing-results dashboard

1. Add an overview with project context, dataset summary, and confirmed configuration.
2. Load recorded metrics from a curated export derived from notebook outputs, label source and run provenance, and keep missing results visibly unavailable.
3. Add interactive Plotly model-comparison, convergence, confusion-matrix, IID/Non-IID class-distribution, dropout, compression, and alpha-sweep views where source values exist.
4. Add explicit caveats for simulated clients, retrospective target timing, one-seed results, payload-only communication estimates, and absent privacy mechanisms.

### Phase 4 - Experiment execution

1. Add a validated experiment form with defaults matching the verified baseline configuration.
2. Support centralized LR/RF, FedAvg/FedProx, IID/Dirichlet Non-IID, dropout, and compression modes already present in the research code.
3. Show preparation, round, and local-training progress without changing algorithm semantics.
4. Save each completed run with config, data fingerprint, seed, metrics, round history, client distributions, communication accounting, and timestamps.
5. Handle cancellation, errors, reruns, and incomplete runs without presenting partial outputs as completed results.

### Phase 5 - Comparison and reporting

1. Compare centralized and federated results on the same split and target classes.
2. Display per-class metrics alongside accuracy, balanced accuracy, macro precision/recall/F1, and OVR ROC-AUC.
3. Generate downloadable tables and a research summary from recorded artifacts, including provenance and limitations.
4. Support selecting and comparing runs without overwriting artifacts.

### Phase 6 - Review and release readiness

1. Review UI usability, light-theme consistency, data validation, reproducibility metadata, and failure states.
2. Check that the original research files remain unchanged.
3. Document local setup and execution only after dependency choices are approved.
4. Treat multi-seed evaluations, early-warning cutoff design, new models, secure aggregation, and differential privacy as separate research decisions, not dashboard implementation defaults.

## Page and interaction outline

- **Overview:** dataset/target summary, verified research configuration, recorded status and limitations.
- **Existing Results:** stored baseline metrics and notebook figures/tables with source labels.
- **Run Experiment:** validated controls, progress by communication round, local training/active clients, saved run record.
- **Model Comparison:** aligned metrics, confusion matrices, and class-wise comparison.
- **Clients and Communication:** IID versus Dirichlet class distributions, server/client round flow, dropout availability and update payload estimates.
- **Reports:** export tables and a run-specific summary with config, metrics, and caveats.

## Risks and decisions to carry forward

- The dataset's large VLE log can dominate load and aggregation time; preserve chunked processing and avoid repeated aggregation where cached artifacts are valid.
- Current notebook outputs depend on in-memory variables and cannot be directly imported as a normal result database. Create a deliberate baseline artifact rather than parsing notebook HTML at every app startup.
- Preprocessing and partitions must be consistent across compared models. Record split and partition seeds and all configuration values.
- Saved outputs are single-seed results. Visuals should not imply statistical confidence intervals.
- The current federated simulation is not a privacy guarantee or real multi-institution communication deployment.

## Approval boundary

Phase 3 dashboard implementation is complete under the user's approval. Do not begin additional development phases or expand the approved scope without further user approval. The original research source files remain protected.
