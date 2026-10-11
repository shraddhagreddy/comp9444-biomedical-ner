# PubMedBERT — Disease NER on NCBI Disease

This folder contains the PubMedBERT experiments for the COMP9444 biomedical NER project:

1. A final PubMedBERT baseline, trained under the same setup as BioBERT
2. A controlled learning-rate variation (3e-5 vs 5e-5)
3. An extension experiment comparing **standard vs class-weighted cross-entropy**, to test whether correcting for label imbalance improves disease recognition

Notebook: `pubmedbert.ipynb`

---

## Data

- **Dataset:** NCBI Disease Corpus, BIO-tagged version from Crichton et al. (2017) (`cambridgeltl/MTL-Bioinformatics-2016`, `NCBI-disease-IOB`). This is the same split used for the BioBERT and BERT baselines.
- **Labels:** `O`, `B-Disease`, `I-Disease`

| Split | Sentences | Mentions |
|---|---|---|
| Train | 5,424 | 5,134 |
| Validation | 923 | 787 |
| Test | 940 | 960 |

---

## Final configuration

| Setting | Value |
|---|---|
| Checkpoint | `microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext` (PubMedBERT, uncased) |
| Model | `BertForTokenClassification` (linear head on the final hidden states) |
| Tokenizer | `BertTokenizerFast`, PubMedBERT vocabulary |
| Label alignment | First subword of each word gets the label; other subwords and special tokens are masked (`-100`) |
| Max sequence length | 256 |
| Learning rate | **3e-5** (selected by validation F1, see below) |
| Batch size | 16 train / 32 eval |
| Epochs | 4 |
| Weight decay | 0.01 |
| Schedule | Linear decay, no warmup (HF Trainer default) |
| Precision | fp16 |
| Checkpoint selection | Best epoch by validation entity-level F1 |
| Seeds | 42, 1, 2 (results reported as mean ± std) |
| Hardware | Google Colab T4 GPU, about 3 min per run |
| Library | `transformers` 5.x (exact version recorded in each `_metrics.json` under `env`) |

**Evaluation:** strict entity-level precision, recall and F1. A predicted entity counts as correct only if its span exactly matches a gold span. This is computed on word-level labels after removing masked subwords.

---

## Results: PubMedBERT baseline

### Learning-rate variation

| Config | Precision | Recall | F1 | Mean val F1 |
|---|---|---|---|---|
| lr 3e-5 | 0.835 ± 0.002 | 0.892 ± 0.009 | 0.863 ± 0.005 | **0.873** |
| lr 5e-5 | 0.851 ± 0.008 | 0.894 ± 0.007 | 0.872 ± 0.007 | 0.871 |

**lr 3e-5 is the final configuration** because it has the higher validation F1. lr 5e-5 scores higher on test, but choosing it on that basis would amount to tuning on the test set. The validation difference is small (0.25 points), well within seed variation, so PubMedBERT is not sensitive to the learning rate in this range.

### Learning curves



- The best checkpoint is at **epoch 2 for all three seeds**.
- Validation loss rises after epoch 1–2 while training loss keeps falling, but validation F1 holds steady. The model becomes overconfident on its errors without losing entity-level accuracy, which is why checkpoints are selected by F1 rather than by loss.
- Training loss is almost identical across seeds. Seed-to-seed variation comes from which checkpoint generalises best, not from differences in optimisation.

---

## Extension: standard vs weighted cross-entropy

### Motivation

In the training set, **91.7% of labelled tokens are `O`**:

| Label | Count | Share |
|---|---|---|
| O | 124,452 | 91.71% |
| B-Disease | 5,134 | 3.78% |
| I-Disease | 6,115 | 4.51% |

(Counts are first-subword labels, the ones that enter the loss. The B-Disease count matches the number of training mentions, which confirms the alignment.)

Under standard cross-entropy, the loss is dominated by easy non-entity tokens, which may bias the model toward predicting `O` and missing entities. **Research question:** does adjusting the loss for label imbalance improve disease entity recognition?

### Method

Class weights were set proportional to the inverse square root of class frequency, then normalised to a mean of 1:

| Label | Weight |
|---|---|
| O | 0.287 |
| B-Disease | 1.416 |
| I-Disease | 1.297 |

This upweights entity tokens by about 4.5–5× relative to `O`. Square-root weighting was chosen over full inverse frequency, which would give about 24× for B-Disease and risk flooding the predictions with false positives. The weights were fixed before training and were not tuned.

Everything else is identical to the final CE configuration (same seeds, hyperparameters and checkpoint selection), so **the only change is the loss function**. It is implemented as a `Trainer` subclass that overrides `compute_loss` with `nn.CrossEntropyLoss(weight=w, ignore_index=-100)`.

### Results

| Model | Loss | Precision | Recall | F1 | Mean val F1 |
|---|---|---|---|---|---|
| BioBERT | CE | 0.856 ± 0.007 | 0.906 ± 0.004 | **0.880 ± 0.006** | 0.860 |
| PubMedBERT | CE | 0.835 ± 0.002 | 0.892 ± 0.009 | 0.863 ± 0.005 | **0.873** |
| PubMedBERT | Weighted CE | 0.835 ± 0.010 | **0.908 ± 0.005** | 0.870 ± 0.008 | 0.860 |

**Paired per-seed differences (wCE − CE)**, where the seed is the same and only the loss changes:

| Metric | Seed 42 | Seed 1 | Seed 2 | Mean |
|---|---|---|---|---|
| Precision | −0.0091 | +0.0175 | −0.0072 | +0.0004 |
| Recall | +0.0031 | +0.0344 | +0.0104 | **+0.0160** |
| F1 | −0.0035 | +0.0254 | +0.0009 | +0.0076 |

**Error breakdown** (test set, summed over 3 seeds):

| | Correct | Boundary | False positive | Missed |
|---|---|---|---|---|
| CE | 2,569 | 266 | 242 | 83 |
| Weighted CE | 2,615 | 256 | 260 | 62 |

*Boundary:* a predicted span that overlaps a gold span but doesn't match it exactly. *False positive:* a predicted span with no overlap with any gold span. *Missed:* a gold span with no overlapping prediction.

**Paired bootstrap on the test set** (10,000 resamples of the 940 test sentences; both models scored on the same resample; differences averaged over the 3 seeds):

| Metric | wCE − CE | 95% CI | P(Δ ≤ 0) |
|---|---|---|---|
| Precision | +0.0004 | [−0.0092, +0.0097] | 0.467 |
| Recall | **+0.0160** | **[+0.0075, +0.0247]** | **0.000** |
| F1 | +0.0076 | [−0.0007, +0.0160] | 0.037 |

The bootstrap captures uncertainty from test-set sampling only (seed variation is reported separately as ± std). Sentences from the same abstract are correlated, but the IOB files carry no document IDs, so sentences were resampled independently. This makes the intervals somewhat too narrow.



Note: validation loss values for weighted CE are not comparable to CE, because the weights change the loss scale. Only the F1 curves are comparable.

### Interpretation

- **Recall improves consistently.** It is higher on all three seeds (+1.6 points on average), its bootstrap 95% CI excludes zero ([+0.8, +2.5] points), and missed entities fall by 25% (83 → 62). This is the expected effect of upweighting entity tokens, and it is the one robust result of the experiment.
- **Precision is unchanged.** The mean difference is +0.04 points with a CI centred on zero, but precision is less stable across seeds (std 0.002 → 0.010). False positives increase only modestly (242 → 260, +7%), so the extra recall costs less precision than expected.
- **The F1 gain is borderline, not reliable.** The mean test F1 is 0.8 points higher, and the bootstrap CI only just includes zero ([−0.07, +1.6] points). However, three things argue against treating this as a real improvement: (1) almost all of the gain comes from one seed (seed 1, whose CE run was the weakest), and the other two seeds change by less than 0.4 points; (2) the CI is optimistic, because correlated sentences were resampled independently; and (3) on **validation, weighted CE is 1.3 points lower**, so a model chosen on validation would be standard CE.
- **Boundary errors are barely affected** (266 → 256) and remain the largest error category.

**Conclusion:** class-weighted cross-entropy shifts PubMedBERT's operating point toward recall rather than improving its overall discrimination. Label imbalance is not the main limitation on NCBI Disease. The dominant remaining errors concern span boundaries, which suggests boundary-aware decoding (for example a CRF layer) is a more promising direction than reweighting. Weighted loss may still be preferable in recall-critical settings, such as screening literature for disease mentions, where a missed entity costs more than a false alarm.

**Caveat:** three seeds are not enough for formal significance testing. Differences of about 1 F1 point are within the variation caused by seeds and by the choice of evaluation split. A similar validation/test disagreement appears in the BioBERT vs PubMedBERT comparison.

---

## Files

| File | Contents |
|---|---|
| `pubmedbert.ipynb` | All code: data loading, training, evaluation, analysis |
| `figures/pubmedbert_ce_curves.png` | Learning curves, standard CE |
| `figures/pubmedbert_wce_curves.png` | Learning curves, weighted CE |
| `results/pubmedbert_lr3e-5_s{42,1,2}_metrics.json` | Final CE runs: test metrics, best val F1, full training log |
| `results/pubmedbert_lr5e-5_s{42,1,2}_metrics.json` | Learning-rate variation runs |
| `results/pubmedbert_wce_s{42,1,2}_metrics.json` | Weighted CE runs (including the class weights used) |
| `results/*_predictions.csv` | Test-set predictions per sentence: `sent_id`, `tokens`, `gold`, `pred` |

## Reproducing

Open `pubmedbert.ipynb` in Colab with a GPU runtime, then run the setup cell. To reproduce the tables without retraining, load the saved `_metrics.json` files with `load_runs(...)` and call `summarise(...)`. To retrain:

```python
run(PUBMED, seed, tag=f"pubmedbert_lr3e-5_s{seed}")                       # standard CE
run(PUBMED, seed, class_weights=w, tag=f"pubmedbert_wce_s{seed}")         # weighted CE
```
