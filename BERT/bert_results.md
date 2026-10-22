# BERT Hyperparameter Tuning Results 

Contains the results of the BERT hyperparameter search for the biomedical named-entity recognition task.

# 1. For NCBI Dataset
## Selected configuration

The best-performing configuration was chosen using the development entity-level F1 score.

- Model: `bert-base-cased`
- Learning rate: `5e-05`
- Epochs: `4`
- Batch size: `16`
- Max sequence length: `256`
- Weight decay: `0.01`
- Selected seed: `2`
- Results: `BERT_hyperparameters/`

## Learning-rate sweep

The learning-rate search compared the following values:

| Learning rate | Validation precision | Validation recall | Validation F1 | Validation loss | Training loss |
|---|---:|---:|---:|---:|---:|
| 5e-05 | 0.8292 | 0.8513 | 0.8401 | 0.0651 | 0.0316 |
| 3e-05 | 0.8092 | 0.8729 | 0.8399 | 0.0655 | 0.0353 |
| 2e-05 | 0.8045 | 0.8679 | 0.8350 | 0.0565 | 0.0412 |

 `5e-05` produced the highest validation F1 among the tested learning rates and was selected for the final configuration.

## Seed robustness check

To assess robustness, the selected configuration was trained with multiple random seeds.

| Seed | Test precision | Test recall | Test F1 | Validation F1 |
|---|---:|---:|---:|---:|
| 42 | 0.8144 | 0.8500 | 0.8318 | 0.8401 |
| 1 | 0.8097 | 0.8729 | 0.8401 | 0.8428 |
| 2 | 0.8370 | 0.8719 | 0.8541 | 0.8471 |

Summary across seeds:

- Mean test F1: `0.8420`
- Standard deviation of test F1: `0.0113`
- Best seed by validation F1: `2`

## Final result

The final model selected for deployment was trained with the configuration above and the seed that achieved the highest development entity-level F1 score. This yielded a test F1 of `0.8541`.

## Artifacts

The following outputs are stored in this folder:

- `best_hyperparameters.json`: selected hyperparameters and checkpoint metadata
- `seed_results.json`: per-seed evaluation metrics and training statistics
- `experiment_results.tsv`: learning-rate sweep results
- `training_validation_curves.png`: training and validation curves
- `test_predictions.tsv`: model predictions on the test set
- `test_errors.tsv`: examples where the model made errors

## Interpretation

The search shows that the `5e-05` learning rate was the strongest candidate in the sweep, while the seed variation indicates that the model is reasonably stable across runs. The best overall performance was obtained with seed `2`.


## 2. BC5CDR evaluation — BERT

**Configuration shown in the notebook**

- Model: `bert-base-cased`
- Learning rate: `5e-05`
- Epochs: `4`
- Batch size: `16`
- Maximum sequence length: `256`
- Weight decay: `0.01`
- Seed: `42`
- Results: `BERT_BC5CDR/`


## Results
**Validation results**

| Precision | Recall | F1 | Validation loss |
|---:|---:|---:|---:|
| 0.8292 | 0.8513 | 0.8401 | 0.0651 |

**Test results**

| Precision | Recall | F1 |
|---:|---:|---:|
| 0.6824 | 0.5757 | 0.6245 |

The model’s best checkpoint was selected using development F1. The test result is from one run, so no multi-seed mean or standard deviation is available.