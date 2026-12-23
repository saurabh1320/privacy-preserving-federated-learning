# Federated Learning Research: Experimental Analysis

## Research objective

Compare the existing FedAvg IID baseline with FedAvg/FedProx under IID and Dirichlet Non-IID client partitions, and compare both federated methods against centralized Logistic Regression and Random Forest on the same OULAD split.

## Dataset and methodology

The modeling table contains 32,593 student-module records and 71 model features. The target classes are Distinction, Fail, Pass, and Withdrawn. The saved grouped split contains 19,584 training rows, 6,538 validation rows, and 6,471 test rows. The source tables used are `studentInfo.csv`, `studentRegistration.csv`, `studentAssessment.csv`, `assessments.csv`, and `studentVle.csv`; their SHA-256 hashes are in every run manifest.
Feature construction and preprocessing follow the existing Phase 2 pipeline: target filtering, one-hot encoding, training-only median imputation, and a training-fitted StandardScaler. The student-grouped 60/20/20 train/validation/test split uses seeds 42 and 43. The reconstructed indices, labels, five input file hashes, and feature/class ordering were checked against Experiment 1 before the new experiments ran. The test set was excluded from training, client partitioning, and threshold selection.

The federated runs use three simulated data partitions, 35 communication rounds, two local epochs, learning rate 0.05, seed 42, Dirichlet alpha 0.3, FedProx mu 0.06, no simulated dropout, and no compression. All three configured clients participated in each round. Centralized estimators use the existing implementation: Logistic Regression (`max_iter=1500`, balanced class weights) and Random Forest (`n_estimators=250`, `min_samples_leaf=2`, balanced-sub-sample class weights), each seeded 42. No real network communication, secure aggregation, or differential privacy is implemented.

## Six-experiment held-out test comparison

| Model | Accuracy | Balanced accuracy | Macro precision | Macro recall | Macro F1 | ROC-AUC OVR |
|---|---:|---:|---:|---:|---:|---:|
| FedAvg IID | 0.8220 | 0.6636 | 0.8050 | 0.6636 | 0.6590 | 0.9284 |
| FedAvg Non-IID | 0.8214 | 0.6619 | 0.7959 | 0.6619 | 0.6557 | 0.9282 |
| FedProx IID | 0.8220 | 0.6636 | 0.8050 | 0.6636 | 0.6590 | 0.9284 |
| FedProx Non-IID | 0.8214 | 0.6619 | 0.7959 | 0.6619 | 0.6557 | 0.9282 |
| Centralized Logistic Regression | 0.8062 | 0.8150 | 0.7678 | 0.8150 | 0.7750 | 0.9561 |
| Centralized Random Forest | 0.8702 | 0.8074 | 0.8401 | 0.8074 | 0.8211 | 0.9670 |

All values in this table are held-out test metrics. Per-round validation metrics are recorded separately in each run’s `validation_metrics.csv` and `histories/` files. Experiment 1 is the pre-existing saved run; it was not rerun or modified.

![Held-out test accuracy.](research_comparison/figures/accuracy_comparison.png)

![Held-out test macro-F1.](research_comparison/figures/macro_f1_comparison.png)

![Held-out test balanced accuracy.](research_comparison/figures/balanced_accuracy_comparison.png)

![Held-out test class-wise F1.](research_comparison/figures/classwise_f1_comparison.png)

![Confusion matrices; rows actual, columns predicted.](research_comparison/figures/six_model_confusion_matrices.png)

![Federated validation macro-F1 by communication round.](research_comparison/figures/validation_convergence.png)

## Class-wise performance

| Model | Class | Precision | Recall | F1 | Support |
|---|---|---:|---:|---:|---:|
| FedAvg IID | Distinction | 0.6061 | 0.0338 | 0.0641 | 591 |
| FedAvg IID | Fail | 0.9258 | 0.6570 | 0.7685 | 1443 |
| FedAvg IID | Pass | 0.6983 | 0.9726 | 0.8129 | 2482 |
| FedAvg IID | Withdrawn | 0.9898 | 0.9908 | 0.9903 | 1955 |
| FedAvg Non-IID | Distinction | 0.5714 | 0.0271 | 0.0517 | 591 |
| FedAvg Non-IID | Fail | 0.9249 | 0.6570 | 0.7682 | 1443 |
| FedAvg Non-IID | Pass | 0.6975 | 0.9726 | 0.8124 | 2482 |
| FedAvg Non-IID | Withdrawn | 0.9898 | 0.9908 | 0.9903 | 1955 |
| FedProx IID | Distinction | 0.6061 | 0.0338 | 0.0641 | 591 |
| FedProx IID | Fail | 0.9258 | 0.6570 | 0.7685 | 1443 |
| FedProx IID | Pass | 0.6983 | 0.9726 | 0.8129 | 2482 |
| FedProx IID | Withdrawn | 0.9898 | 0.9908 | 0.9903 | 1955 |
| FedProx Non-IID | Distinction | 0.5714 | 0.0271 | 0.0517 | 591 |
| FedProx Non-IID | Fail | 0.9249 | 0.6570 | 0.7682 | 1443 |
| FedProx Non-IID | Pass | 0.6975 | 0.9726 | 0.8124 | 2482 |
| FedProx Non-IID | Withdrawn | 0.9898 | 0.9908 | 0.9903 | 1955 |
| Centralized Logistic Regression | Distinction | 0.4309 | 0.8122 | 0.5630 | 591 |
| Centralized Logistic Regression | Fail | 0.8283 | 0.7859 | 0.8065 | 1443 |
| Centralized Logistic Regression | Pass | 0.8130 | 0.6708 | 0.7351 | 2482 |
| Centralized Logistic Regression | Withdrawn | 0.9990 | 0.9913 | 0.9951 | 1955 |
| Centralized Random Forest | Distinction | 0.6492 | 0.5448 | 0.5925 | 591 |
| Centralized Random Forest | Fail | 0.9117 | 0.8011 | 0.8528 | 1443 |
| Centralized Random Forest | Pass | 0.8004 | 0.8920 | 0.8438 | 2482 |
| Centralized Random Forest | Withdrawn | 0.9990 | 0.9918 | 0.9954 | 1955 |

## Validation summary and convergence

- FedAvg IID: final validation macro-F1 0.6557.
- FedAvg Non-IID: final validation macro-F1 0.6518.
- FedProx IID: final validation macro-F1 0.6557.
- FedProx Non-IID: final validation macro-F1 0.6517.
- Centralized Logistic Regression: final validation macro-F1 0.7934.
- Centralized Random Forest: final validation macro-F1 0.8215.

## Comparative findings

- Random Forest has the highest test accuracy (0.8702) and macro-F1 (0.8211) in this six-run cohort. Logistic Regression has the highest balanced accuracy (0.8150). These are metric-specific single-seed results, not proof of general superiority.
- For FedAvg, Non-IID minus IID test macro-F1 is -0.0033; balanced accuracy difference is -0.0017. FedProx differences are similarly small in this one-seed run.
- Within IID, FedAvg vs FedProx macro-F1 differs by +0.000000; under Non-IID the difference is +0.000000. These are not evidence of a robust advantage for either algorithm.
- Compared with the best federated test macro-F1 (0.6590), centralized Random Forest is +0.1621. Centralized Logistic Regression has stronger balanced accuracy than the federated models, but it uses the existing balanced class-weight objective while federated softmax does not; this implementation difference limits attribution.
- Non-IID partition counts and per-client label distributions are saved under each federated run’s `client_distributions/`; sample indices and round participation IDs are also persisted.
- All four federated runs completed 35 rounds with all three clients participating. Each recorded 120,960 bytes of client update payload under the current estimate. This excludes downlink model transfer, protocol headers, retransmission, encryption, and network latency; it is not a measured communication-time result.
- Distinction-class precision/recall/F1 and confusion matrices are listed above and in `classwise_comparison.csv`. See `CLASSWISE_PERFORMANCE_ANALYSIS.md` for the baseline’s verified class skew, error pattern, and validation-only threshold diagnostic.

## Limitations

One seeded run per configuration does not quantify run-to-run variance. FedAvg/FedProx comparisons are confined to the selected optimizer, fixed local epochs, and alpha. OULAD features aggregate full-course assessment and VLE activity, so this retrospective classification setup does not establish an early-warning prediction horizon. Client partitions simulate distribution of one dataset rather than separate real institutions. Centralized models use class weighting while the current federated softmax objective does not; therefore centralized-versus-federated differences include this existing implementation distinction.

## Future research directions

Subject to methodology approval, evaluate repeated seeds; alpha sweeps and client counts; controlled client availability/dropout; update quantization; and separately labeled class-imbalance interventions (client-compatible class-weighted loss, resampling, or focal loss). Any early-warning study should define a temporal feature cutoff and rebuild features without future information. Report uncertainty and validation-selected settings without using the test set for tuning.

## Conclusion

The five requested remaining experiments completed against the verified OULAD inputs and shared split. The generated comparison artifacts support a descriptive six-model analysis. The results identify Random Forest as strongest by accuracy and macro-F1, and Logistic Regression by balanced accuracy in this particular cohort; further seeds and approved robustness studies are needed before drawing broader claims.
