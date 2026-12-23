# Class-wise Performance Analysis — FedAvg IID Baseline

Baseline run ID: `20261209-131008-b8607e`. Existing saved model and predictions were analyzed; training was not rerun.
The modeling table was reconstructed from the current OULAD source files and its train/validation/test indices and labels were verified against the saved run before calculating split counts.

## Split class distributions

Counts are in encoded label order as shown below; row percentages are within each split.

| Class | Training | Training % | Validation | Validation % | Test | Test % |
|---|---:|---:|---:|---:|---:|---:|
| Distinction | 1794 | 9.16% | 639 | 9.77% | 591 | 9.13% |
| Fail | 4189 | 21.39% | 1420 | 21.72% | 1443 | 22.30% |
| Pass | 7412 | 37.85% | 2467 | 37.73% | 2482 | 38.36% |
| Withdrawn | 6189 | 31.60% | 2012 | 30.77% | 1955 | 30.21% |

## Test-set class metrics

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Distinction | 0.6061 | 0.0338 | 0.0641 | 591 |
| Fail | 0.9258 | 0.6570 | 0.7685 | 1443 |
| Pass | 0.6983 | 0.9726 | 0.8129 | 2482 |
| Withdrawn | 0.9898 | 0.9908 | 0.9903 | 1955 |

## Confusion matrix

Rows are actual labels; columns are predicted labels.

| Actual \ Predicted | Distinction | Fail | Pass | Withdrawn |
|---|---:|---:|---:|---:|
| Distinction | 20 | 1 | 570 | 0 |
| Fail | 7 | 948 | 469 | 19 |
| Pass | 3 | 64 | 2414 | 1 |
| Withdrawn | 3 | 11 | 4 | 1937 |

## Probability and Distinction-to-Pass errors

Saved test probabilities have mean predicted values: Distinction 0.1392; Fail 0.2009; Pass 0.3583; Withdrawn 0.3016.
Per true class, the mean probability assigned to its correct class is: Distinction 0.2839; Fail 0.4619; Pass 0.5932; Withdrawn 0.7749.
Of 591 actual Distinction students, 570 were predicted as Pass (96.45%).
This pattern is consistent with overlapping feature representations and the weaker recall for Distinction. These measurements alone do not establish a causal explanation.

## Class imbalance and likely error sources

Distinction represents 9.16% of training rows, versus 37.85% for Pass. The softmax federated training objective in the current implementation minimizes sample-mean cross-entropy without class weighting, so majority-class examples contribute more total gradient updates. The fixed 71-feature representation includes retrospective assessment and VLE aggregates; overlapping or noisy signals, rare-class feature variation, a single seeded partition, and limited local optimization are plausible contributors. They are hypotheses, not individually tested causes.

## Improvement options (not applied)

- **Class weighting:** could increase the loss contribution of minority outcomes, but would change the training objective. The current centralized baselines already use balanced class weights; the federated softmax implementation does not expose matching weights.
- **Oversampling:** could rebalance client training rows, but would change local sample multiplicities and the effective aggregation weights; keep as a separately labeled exploratory experiment.
- **Focal loss:** not implemented by the current softmax-gradient routine. It requires a new loss and gradient and therefore is a methodology change requiring separate approval.
- **Decision threshold:** a validation-only one-vs-rest Distinction threshold diagnostic was computed from the already saved baseline weights. It does not alter the model or use test labels for selection. The threshold maximizing validation macro-F1 in the coarse 0.05–0.75 grid was 0.30; validation macro-F1=0.7610, Distinction precision=0.5789, recall=0.4304. This is exploratory and is not a baseline test result.

No baseline model, result, or methodology was changed.
