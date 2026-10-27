# BERT disease NER experiments

This folder contains the project's general-domain BERT token-classification experiments for disease named entity recognition (NER). The models are fine-tuned on BIO-tagged NCBI Disease data and evaluated with entity-level metrics.

## Contents

- `BERT_results/` — experiment using a learning rate of `3e-5`.
- `BERT_results_lr(2e-5)/` — experiment using a learning rate of `2e-5`.
- `BERT_hyperparameters/` — configuration and hyperparameter experiment, including saved predictions and learning-curve output from the notebook.
- `BERT_BC5CDR/` — saved BERT model and BC5CDR test predictions, errors, learning curves, selected hyperparameters, and seed summary.
- `BERT_BIORED/` — BioRED training/validation learning curves.

The notebooks contain the training, validation, test evaluation, and prediction-saving steps. Read the configuration cells in the notebook you choose before running it; they define the model name, training settings, and output locations.

## Setup

The notebooks use PyTorch for model training, Hugging Face Transformers for BERT tokenization and model loading, scikit-learn and pandas for data preparation and evaluation, Hugging Face Datasets for dataset handling, and Matplotlib for plots. Install these packages in the notebook environment. In Jupyter or Google Colab, run:

```bash
!pip install -q torch transformers scikit-learn pandas datasets matplotlib
```

For a local terminal, use `python -m pip install torch transformers scikit-learn pandas datasets matplotlib`. The notebooks can be opened in Jupyter or Google Colab. A CUDA-enabled PyTorch installation is recommended for faster training; PyTorch can also run on CPU.

## Data and running an experiment

The training notebooks expect the NCBI Disease train, development, and test splits in TSV format. In the notebook's working directory, provide `train.tsv`, `devel.tsv`, and `test.tsv`, or edit the data-loading cells to point to your copies. The NCBI source corpus files in `EDA/data/ncbi_disease/` are raw corpus files, so use the same preprocessing and BIO-format split files expected by the selected notebook.

Open one of the notebooks and run its cells in order. The notebooks may download the pretrained BERT tokenizer and model from Hugging Face on first use, so internet access is required then. Some notebook cells save checkpoints or plots to a Google Drive path; change those output paths if you are running locally.

## BC5CDR cross-dataset evaluation

The BC5CDR experiment measures cross-dataset transfer: BERT is trained and selected using the NCBI Disease training and development data, then evaluated on the BC5CDR test set without fine-tuning on BC5CDR. This tests how well the NCBI-trained model generalizes to a different disease corpus.

`BERT_BC5CDR/` contains the saved model and BC5CDR evaluation artifacts. The recorded configuration is `bert-base-cased`, learning rate `5e-5`, batch size `16`, maximum sequence length `256`, four epochs, weight decay `0.01`, and seed `42`. `best_hyperparameters.json` records development entity-level F1 as the selection metric. `experiment_results.tsv` records the learning-rate comparison, and `training_validation_curves.png` shows the training and validation curves.

The BC5CDR test summary in `seed_results.json` reports **68.24% precision, 57.57% recall, and 62.45% entity-level F1** for seed 42. `test_predictions.tsv` contains sentence text, gold and predicted entities, and gold and predicted BIO tags. `test_errors.tsv` contains error examples. This is a single-seed result, so it is not a multi-seed average like the NCBI result below. The folder contains the saved model and evaluation outputs; use the project's BC5CDR evaluation workflow and the NCBI-trained checkpoint to rerun the cross-dataset evaluation.

## BioRED experiment

BioRED source splits are in `EDA/data/BIORED/` (`Train.PubTator.tsv`, `Dev.PubTator.tsv`, and `Test.PubTator.tsv`). The available BERT artifact is `BERT_BIORED/training_validation_curves.png`, which compares learning rates `2e-5`, `3e-5`, and `5e-5` over four epochs. From the plotted validation entity F1, `3e-5` reaches the highest value at about **0.840 at epoch 4**; `5e-5` peaks at about **0.839 at epoch 3**, and `2e-5` at about **0.835 at epoch 3**. The curves show training loss decreasing while validation loss rises after the first epoch, so checkpoint selection should use validation entity F1 rather than training loss.

The repository currently has no saved BioRED test precision, recall, F1, predictions, or evaluation JSON for this BERT run. Treat the values above as approximate validation-curve readings, not held-out test results. A final BioRED result requires recording test-set entity-level metrics and predictions after selecting the checkpoint using the development split.

## Evaluation and reported result

The notebooks evaluate disease mentions using entity-level precision, recall, and F1, where a predicted entity is correct when its span matches the gold span. The repository's reported BERT NCBI Disease test result is **82.03% precision, 86.49% recall, and 84.20% F1** (mean ± standard deviation over seeds 42, 1, and 2). The BC5CDR score above is a separate single-seed cross-dataset test result from the NCBI-trained model. Refer to the experiment notebooks and the root README for the full comparison and configuration details.

## Hardware and software environment

BERT experiments were run in Google Colab using a **Tesla T4 GPU**.

- **GPU:** NVIDIA Tesla T4
- **Environment:** Google Colab
- **Python:** Colab-provided Python runtime
- **Deep learning framework:** PyTorch
- **Libraries:** `transformers`, `scikit-learn`, `pandas`, `datasets`, `matplotlib`

The runtime’s Python and CUDA versions can change over time. Check the active Colab runtime when reproducing the experiments.
