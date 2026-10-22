# Comparative Evaluation of Biomedical Disease Named Entity Recognition Models

**COMP9444 — Neural Networks and Deep Learning | UNSW Sydney**

This repository investigates **biomedical disease named entity recognition (NER)** using pretrained language models and classical machine-learning baselines. The core task is to identify disease mentions in biomedical text using BIO labels (`B-Disease`, `I-Disease`, `O`). We compare in-domain performance, generalisation to a second corpus, class-imbalance strategies, and parameter-efficient fine-tuning. The repository also contains prototype components for downstream NER inference and chemical–disease relation extraction.

## Project objectives

- Compare **BERT**, **BioBERT**, and **PubMedBERT** on the NCBI Disease corpus.
- Evaluate classical **Linear SVM** and **LightGBM** NER baselines.
- Investigate **class-weighted cross-entropy** for PubMedBERT.
- Assess cross-dataset transfer from **NCBI Disease** to **BC5CDR Disease**, without target-dataset fine-tuning.
- Explore **LoRA/PEFT** as an alternative to full fine-tuning.
- Demonstrate how disease NER outputs can support downstream biomedical applications, while documenting the limitations of the available entity types.

## Project Architecture

The following flowchart illustrates the overall project pipeline, including dataset preprocessing, classical and Transformer-based NER models, fine-tuning experiments, cross-dataset evaluation, and downstream relation extraction.


flowchart TD
    A["Biomedical Datasets<br/>NCBI Disease / BC5CDR"]
    B["Preprocessing<br/>BIO Labels, Tokenisation, Data Splits"]

    A --> B

    B --> C["Classical NER Baselines<br/>Linear SVM / LightGBM"]
    B --> D["Transformer NER Models<br/>BERT / BioBERT / PubMedBERT"]

    D --> E["Fine-tuning Experiments<br/>Class-weighted Loss / LoRA"]

    C --> F["In-Domain Evaluation<br/>NCBI Disease"]
    D --> F
    E --> F

    F --> G["Cross-Dataset Evaluation<br/>BC5CDR Disease"]
    G --> H["NER Error Analysis<br/>Missed Entities / Boundary Errors / False Positives"]

    A --> I["BC5CDR Gold Entity Annotations"]
    I --> J["Chemical-Disease Candidate Generation<br/>Same-Sentence Pairs"]
    J --> K["BiomedBERT Relation Classifier"]
    K --> L["Relation Extraction Evaluation<br/>Precision / Recall / F1"]

    classDef data fill:#dbeafe,stroke:#60a5fa,color:#172033
    classDef model fill:#ede9fe,stroke:#a78bfa,color:#172033
    classDef evaluation fill:#dcfce7,stroke:#4ade80,color:#172033
    classDef downstream fill:#fef3c7,stroke:#fbbf24,color:#172033

    class A,B,I data
    class C,D,E,K model
    class F,G,H,L evaluation
    class J downstream


## Repository structure

| Directory | Contents |
| --- | --- |
| [`BERT/`](BERT/) | General-domain BERT experiments, hyperparameter search, saved predictions, metrics, and training curves. |
| [`BioBERT/`](BioBERT/) | BioBERT fine-tuning, multi-seed results, predictions, and error analysis. |
| [`PubMedBERT/`](PubMedBERT/) | PubMedBERT training, learning-rate comparisons, and standard vs. weighted cross-entropy experiments. |
| [`svm/`](svm/) | Linear SVM disease NER baseline, notebook, model artifact, predictions, and evaluation outputs. |
| [`LightGBM/`](LightGBM/) | LightGBM baseline, validation search, predictions, metrics, and feature-importance plot. |
| [`PEFT/`](PEFT/) | LoRA fine-tuning experiments, per-seed predictions, efficiency statistics, and results summaries. |
| [`CrossDataset/`](CrossDataset/) | BC5CDR evaluation notebook, dataset annotation statistics, and cross-dataset scores. |
| [`EDA/`](EDA/) | NCBI Disease corpus data, exploratory analysis, plots, and statistics. |
| [`Dataset/BC5CDR/`](Dataset/BC5CDR/) | BC5CDR train/development/test data used by repository experiments. |
| [`NER_Integration/`](NER_Integration/) | Disease NER inference interface, structured entity outputs, examples, tests, and pinned dependencies. |
| [`RelationExtraction/`](RelationExtraction/) | Chemical-induced disease relation extraction notebook, predictions, and task documentation. |
| [`Evaluation_Literature/`](Evaluation_Literature/) | Literature review notes and research papers. |

## Datasets and evaluation

**NCBI Disease** is the primary training and in-domain evaluation corpus. Its standard sentence splits contain 5,424 training, 923 validation, and 940 test sentences. The Transformer experiments use BIO-formatted disease annotations and evaluate exact entity spans.

**BC5CDR Disease** is used for cross-dataset evaluation. The test set contains 500 abstracts, 4,988 sentences, and 4,420 disease mentions. The cross-dataset evaluation reuses NCBI-trained models without further fine-tuning on BC5CDR. Different annotation conventions and mention characteristics mean these scores should be interpreted as domain-transfer results, not a like-for-like replication of the NCBI test set.

The main metric is **entity-level precision, recall, and F1**: a predicted mention counts as correct, only when its entity span matches the reference annotation. The three main Transformer in-domain results are reported as mean ± standard deviation over seeds **42, 1, and 2**. The BioBERT and PubMedBERT BC5CDR results use **one saved checkpoint per model**, rather than three-seed averages.

## Main results

### NCBI Disease — Transformer models

| Model | Precision (%) | Recall (%) | F1 (%) |
| --- | ---: | ---: | ---: |
| BERT | 82.03 ± 1.46 | 86.49 ± 1.29 | 84.20 ± 1.13 |
| **BioBERT** | **85.72 ± 1.10** | **90.63 ± 0.54** | **88.10 ± 0.84** |
| PubMedBERT | 83.49 ± 0.22 | 89.20 ± 1.11 | 86.25 ± 0.64 |

### Cross-dataset disease NER — BC5CDR

| NCBI-trained model | BC5CDR entity F1 (%) |
| --- | ---: |
| BioBERT | 67.82 |
| PubMedBERT | 68.81 |
| Linear SVM | 25.52 |
| LightGBM | 32.94 |

The classical baselines have separate feature extraction and evaluation implementations. Check their notebooks before treating every row as a strictly controlled head-to-head comparison.

### Additional experiments

- **Class-weighted PubMedBERT:** the experiment summary reports an increase in mean test F1 from **86.25% to 87.01%**, alongside fewer missed entities and more false positives. The reported bootstrap confidence interval for the difference includes zero, so the improvement should not be treated as statistically established. Verify that the standard-loss comparison uses the same final run set before publishing a definitive paired comparison.
- **Classical baselines (NCBI Disease):** Linear SVM **73.56%** entity F1; LightGBM **64.11%** entity F1, as exported in their respective `results/` CSV files.
- **PEFT:** `PEFT/results/summary.csv` reports **86.32%** mean F1 for PubMedBERT LoRA (rank 8) and **68.42%** for Qwen 0.5B LoRA (rank 16). These are separate experiments; consult the notebook for their configurations and comparability.

## Downstream components

### Disease NER inference

[`NER_Integration/`](NER_Integration/) exposes disease mentions with text, character offsets, labels, confidence scores, and entity IDs. Its README explains how to run the inference script and automated tests. 

### Relation extraction

[`RelationExtraction/`](RelationExtraction/) contains a BiomedBERT-based binary classifier for **chemical-induced disease (CID)** relations on BC5CDR, plus predictions and documentation. It predicts chemical–disease relationships using candidate entity pairs. Because the main NER models detect **diseases only**, an end-to-end chemical–disease pipeline also needs chemical entity spans from a separate recogniser or supplied annotations. The existing RE notebook should not be described as fully integrated with the disease-only NER interface until that connection is tested.

## Running the project

1. Clone the repository and open it from the project root.
2. Use **Python 3.11** for the documented NER inference environment; other experimental notebooks may require their own environments (including GPU-backed Colab sessions).
3. Follow the notebook and README in the relevant model directory for dataset loading, package installation, training, and evaluation.
4. For the NER inference demo, follow [`NER_Integration/README.md`](NER_Integration/README.md) and install its pinned dependencies from [`NER_Integration/requirements.txt`](NER_Integration/requirements.txt) or the documented lock file.
5. Run the relevant notebook to reproduce metrics and outputs. Some training notebooks require downloads of pretrained Hugging Face models, and saved fine-tuned checkpoints are not consistently included in this repository.


## Reproducibility and limitations

- Checkpoint selection is based on validation performance, not the test set.
- NCBI three-seed averages and BC5CDR single-checkpoint scores have different variability coverage.
- Disease-only BIO tags do not provide chemical or gene entities for relation extraction.
- The NER integration demo currently uses a public model rather than the team's trained checkpoints.
- Reported downstream examples should be distinguished from benchmark evaluations with gold annotations.
- Model artifacts and external datasets may need to be downloaded separately, depending on the experiment.

## References and acknowledgements

Core resources include the **NCBI Disease Corpus**, **BC5CDR**, **BERT**, **BioBERT**, and **PubMedBERT/BiomedBERT** publications. See the accompanying report and [`Evaluation_Literature/`](Evaluation_Literature/) for the research context and full bibliographic references.

This repository was developed as a group project for **COMP9444 at UNSW Sydney**.
