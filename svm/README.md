# SVM Baseline — Biomedical Disease NER

## Overview
This folder contains a Linear Support Vector Machine (SVM) baseline for biomedical disease Named Entity Recognition (NER). The model is trained on the NCBI Disease dataset and evaluated on both NCBI Disease and BC5CDR to assess cross-dataset generalisation.

## Implementation
The model uses `LinearSVC` with handcrafted token-level features, including word shapes, prefixes, suffixes, capitalisation and neighbouring tokens.

Hyperparameter tuning was performed using the validation set, with the best regularisation parameter selected as `C = 0.1`.

## Results

| Dataset | Entity-level F1 |
|---|---|
| NCBI Disease (Test) | 73.56% |
| BC5CDR Disease (Cross-dataset) | 25.52% |

Performance is evaluated using strict entity-level F1 with `seqeval`.

## Running the Model

1. Install the required dependencies: `scikit-learn`, `seqeval`, `pandas` and `numpy`.
2. Open `svm_ner.ipynb` in Jupyter Notebook.
3. Update the dataset paths if necessary.
4. Run all cells sequentially to reproduce training and evaluation.
