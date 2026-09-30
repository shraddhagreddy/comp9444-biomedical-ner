# BioBERT Baseline — NCBI Disease NER

## 1. What BioBERT is

BioBERT (Lee et al., 2020, *Bioinformatics*) is a biomedical language model built by taking
BERT-base (cased) and continuing its pretraining on large biomedical corpora: PubMed abstracts
and PubMed Central (PMC) full-text articles. It uses the same pretraining objective as BERT
(masked language modelling) and exactly the same architecture — 12 transformer layers, 768 hidden
units, ~110M parameters. The only difference from BERT is the data it was pretrained on.

We used `dmis-lab/biobert-base-cased-v1.1` from Hugging Face.

## 2. How it differs from BERT, and why biomedical pretraining helps

General BERT was pretrained on Wikipedia and BooksCorpus, which contain relatively little biomedical
text. Biomedical writing has a very different distribution: rare disease names
("aspartylglucosaminuria"), gene symbols ("BRCA1", "APC"), heavy use of abbreviations, and
domain-specific phrasing.

BioBERT keeps BERT's original WordPiece vocabulary, so biomedical terms are still split into
subwords (e.g. "telangiectasia" → several pieces). However, through continued pretraining on
biomedical text, the model learns what these subword combinations mean in biomedical contexts. This
gives better contextual representations of domain terms, which is especially useful for NER, where
recognising an entity depends on understanding both the term and its surrounding context.

The BioBERT paper reports that this domain-specific pretraining improves F1 over BERT on NCBI Disease
(reported: BERT ≈ 85.6, BioBERT v1.1 ≈ 89.7 — **[verify against the paper's NER results table]**).

## 3. Experimental setup

**Dataset.** NCBI Disease Corpus in BIO format (source: `cambridgeltl/MTL-Bioinformatics-2016`,
derived from the official NCBI corpus). Labels: `O`, `B-Disease`, `I-Disease`.

| Split | Sentences | Disease mentions |
|---|---|---|
| Train | 5,424 | 5,134 |
| Validation | 923 | 787 |
| Test | 940 | 960 |

Validation and test mention counts match the official corpus exactly. The official training set has
5,145 mentions; this BIO version has 5,134 (11 fewer), likely due to mentions lost during BIO
conversion (e.g. overlapping annotations). The difference is negligible for results.

**Model and training configuration.**

| Setting | Value |
|---|---|
| Model | dmis-lab/biobert-base-cased-v1.1 |
| Lowercasing | Disabled (`do_lower_case=False`) |
| Learning rate | 3e-5 |
| Batch size | 16 |
| Epochs | 4 |
| Max sequence length | 256 subword tokens |
| Weight decay | 0.01 |
| Random seed | 42 |
| Precision | fp16 (mixed precision) |
| Hardware | Google Colab T4 GPU (~2 min 45 s training) |

**Label alignment.** BioBERT's tokenizer splits words into subwords, but labels are per word. We
used the *first-subword-only* rule: the first subword of each word receives the word's label, while
later subwords and special tokens ([CLS], [SEP]) receive -100 and are ignored in both the loss and
evaluation. Each word is therefore scored exactly once, giving word-level evaluation consistent with
standard NER reporting. A check confirmed every sentence in all three splits had exactly one label
per word, so no sentence was truncated at 256 tokens.

**Evaluation.** Strict entity-level precision, recall and F1: a predicted entity counts as correct
only if its start and end exactly match a gold entity. The best checkpoint was selected by
validation F1, and the test set was evaluated once at the end.

## 4. Results

| Split | Precision | Recall | F1 |
|---|---|---|---|
| Validation (best epoch: 3) | 0.840 | 0.874 | 0.857 |
| **Test** | **0.869** | **0.913** | **0.890** |

Our test F1 of 0.890 is in line with the score reported in the BioBERT paper, which suggests the
pipeline is implemented correctly.

**Training dynamics.**

| Epoch | Train loss | Val loss | Val F1 |
|---|---|---|---|
| 1 | 0.089 | 0.043 | 0.835 |
| 2 | 0.020 | 0.048 | 0.849 |
| 3 | 0.009 | 0.054 | 0.857 |
| 4 | 0.004 | 0.063 | 0.856 |

Validation loss was lowest after epoch 1 and rose afterwards while training loss kept falling, a
classic sign of overfitting. However, validation F1 continued to improve until epoch 3. This is
because loss measures confidence: as the model fits the training data it becomes overconfident, and
its remaining mistakes are heavily penalised by the loss. F1 depends only on the most likely label,
and more of those predictions were becoming correct. We therefore selected the model by validation F1
(epoch 3), not by validation loss.

Test F1 was higher than validation F1 (0.890 vs 0.857). Since no settings were tuned on the test set,
this reflects differences in difficulty between the two splits rather than leakage.

Precision was consistently lower than recall: the model finds most disease mentions, and most lost
points come from boundary errors and extra predictions (see Section 5).


## 5. Error analysis

We manually inspected a random sample of 15 incorrectly predicted test sentences and categorised each
wrong entity.

| Category | Count | Examples |
|---|---|---|
| Boundary error | 7 | "iron overload" → "overload"; "low frontal hairline" → "low"; "adenomas" → "multiple adenomas" |
| False positive | 5 | "total deficiency", "tumors", "Skin photosensitivity" |
| Missed entity | 4 | "disorder of glycoprotein metabolism", "myocardial involvement" |
| Composite mention | 2 | "colorectal adenomas and carcinoma" predicted as two separate entities |

**Key findings.**

- **Boundary errors dominate.** The model both truncates entities ("overload", "nystagmus") and
  over-extends them by including modifiers ("Classical familial adenomatous polyposis",
  "non - FAP colorectal cancer"). Under strict evaluation, each boundary error counts as both a false
  positive and a false negative, which explains much of the gap between precision and recall.
- **Descriptive phrases are harder than names.** Missed entities tend to describe a condition
  ("disorder of glycoprotein metabolism", "myocardial involvement") rather than name one.
- **Composite mentions follow an annotation convention.** NCBI annotates coordinated phrases such as
  "adenomas and carcinoma" as a single mention; the model's split is linguistically reasonable but
  scored as wrong.
- **Abbreviations are a strength.** Rare abbreviations such as AGU, SWS, XLDCM, SCA3, FAP and CD were
  all recognised correctly, plausibly a benefit of biomedical pretraining.
- **Some errors reflect annotation inconsistency.** "APC" is labelled as a disease in one test
  sentence but not in a near-identical one, and several "false positives" (e.g. "Skin
  photosensitivity", "saccade hypometria") are arguably valid disease or symptom mentions.

**Suggestion for evaluation:** reporting a lenient (overlap-based) F1 alongside strict F1 would
quantify how much of the remaining error is due to boundaries alone.

## 6. Training issues

1. **Tokenizer lowercasing.** The BioBERT tokenizer on Hugging Face lowercased input by default
   ("BRCA1" → "br ##ca ##1"), even though BioBERT is a cased model. Fixed by loading with
   `do_lower_case=False`, plus an assertion in the notebook to catch any regression.
2. **Missing `model_type` in config.** `AutoModelForTokenClassification` failed because BioBERT's
   `config.json` predates current `transformers` conventions. Fixed by loading with
   `BertForTokenClassification` directly.
3. **seqeval installation failure.** The `seqeval` metric library failed to install on Colab.
   Replaced it with an equivalent strict entity-level P/R/F1 implementation, verified to produce
   identical scores to seqeval on randomised test cases.

No other failed runs.

## Reference

Lee, J., Yoon, W., Kim, S., Kim, D., Kim, S., So, C. H., & Kang, J. (2020). BioBERT: a pre-trained
biomedical language representation model for biomedical text mining. *Bioinformatics*, 36(4),
1234–1240.