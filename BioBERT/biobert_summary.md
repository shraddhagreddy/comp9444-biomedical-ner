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
|---