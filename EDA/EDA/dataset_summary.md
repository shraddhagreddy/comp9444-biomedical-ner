# NCBI Disease Corpus — Dataset Summary & EDA


## 1. Source and format

- **Source:** NCBI Disease Corpus (Doğan, Leaman & Lu, 2014), https://www.ncbi.nlm.nih.gov/CBBresearch/Dogan/DISEASE/. We use the official train / development / test split files (`NCBItrainset_corpus.txt`, `NCBIdevelopset_corpus.txt`, `NCBItestset_corpus.txt`), stored in `data/ncbi_disease/`.
- **Annotation format (PubTator):** each abstract is a block of lines separated by a blank line:
  ```
  10192393|t|A common human skin tumour is caused by activating mutations in beta-catenin.
  10192393|a|WNT signalling orchestrates a number of developmental programs. ...
  10192393	15	26	skin tumour	DiseaseClass	D012878
  ```
  `|t|` = title, `|a|` = abstract, and each annotation line is
  `PMID  start  end  mention  type  concept_id`. Offsets are character offsets into `title + " " + abstract`. The concept ID links the mention to MeSH (e.g. `D012878`) or OMIM (e.g. `OMIM:...`); composite mentions carry several IDs joined by `|` or `+`.
- **Annotation types:** `SpecificDisease` (e.g. *Duchenne muscular dystrophy*), `DiseaseClass` (e.g. *cancer*), `Modifier` (disease word used as a modifier, e.g. *breast cancer* in "breast cancer patients"), `CompositeMention` (e.g. *breast and ovarian cancer*).
- **For NER** these four types are normally collapsed into a single `Disease` class and converted to token-level **BIO** tags (`B-Disease`, `I-Disease`, `O`). This is the setup the BERT/BioBERT baselines use. Example (`bio_example.csv`):

  | token | A | common | human | skin | tumour | is | caused |
  |---|---|---|---|---|---|---|---|
  | tag | O | O | O | B-Disease | I-Disease | O | O |

- **Data quirk:** one training mention (PMID 10923035) has a mention string that does not exactly match the text at its offsets (the quote marks in *generalized epilepsy and febrile seizures " plus "* are replaced by spaces). The notebook takes every mention directly from the text using its offsets, so this has no effect on the statistics. All other 6,891 mentions match exactly.

- **Files not used:** `NCBI_corpus.zip` (`NCBI_corpus_training/development/testing.txt`) is an older release of the same 793 abstracts, with pre-tokenized text and inline `<category="...">` tags and no concept IDs. We use the PubTator-format files because they are the standard version used by BioBERT and other benchmarks.

## 2. Core statistics

| Split | Abstracts | Disease mentions | Unique mention strings | Unique concepts | Tokens* | Mentions / abstract |
|---|---|---|---|---|---|---|
| Train | 593 | 5,145 | 1,580 | 670 | 136,086 | 8.68 |
| Dev | 100 | 787 | 347 | 176 | 23,969 | 7.87 |
| Test | 100 | 960 | 404 | 203 | 24,495 | 9.60 |
| **Total** | **793** | **6,892** | **1,999** | **790** | **184,550** | **8.69** |

\*Word/punctuation tokens from a simple regex tokenizer, not WordPiece. WordPiece counts will be higher.

Annotation types (all splits): SpecificDisease 3,939 (57.2%), Modifier 1,767 (25.6%), DiseaseClass 1,016 (14.7%), CompositeMention 170 (2.5%). Every abstract contains at least one disease mention.

Concrete annotation examples (with surrounding context) are in `examples.csv`, covering every annotation type, the longest mentions and abbreviation mentions.

## 3. Plots and interpretation

### `entity_frequency.png` — frequent and rare entities
The left panel shows the 20 most frequent mention strings. **Abbreviations dominate the top of the list**: *DM* (myotonic dystrophy, 176), *APC*, *DMD*, *ALD*, *PWS*, *A-T*, *HD*, *WAS*, *VHL*, *PKU*, *FAP*. Several of these are ambiguous: *APC* is also the name of the gene, and *WAS* (Wiskott–Aldrich syndrome) collides with the English word "was" if text is lower-cased. This means the model must use context, and that **cased models/tokenizers are preferable**. The right panel (log–log rank–frequency) shows a classic long tail: **61.3% of the 1,999 unique mention strings occur only once** (1,226 singletons). Rare entities are therefore the norm, not the exception, and memorising surface forms will not be enough.

### `entity_length.png` — entity-length distribution
Mentions average **2.2 tokens**. 43.1% are a single token and 27.5% are two tokens, but 16.3% are four tokens or longer, up to 22 tokens (e.g. *Glucose-6-phosphate dehydrogenase (G6PD; EC 1. 1. 1. 49) deficiency*). Long mentions with internal punctuation, parentheses and abbreviations are where **boundary errors** are most likely (predicting only *G6PD deficiency*, or splitting the span in two). Under strict entity-level F1 these count as both a false positive and a false negative.

### `document_length.png` — document length and mention density
Abstracts (title + abstract) are 53–590 tokens long, mean ≈ 233, and the dev/test length distributions are similar to train. Five abstracts exceed 512 word tokens, and after WordPiece tokenization more will exceed BERT's **512-subword limit**. The pipeline must therefore split into sentences or sliding windows rather than feed whole abstracts. The right panel shows that mention density varies a lot (1 to 30 mentions per abstract, mean 8.7), with a right-skewed tail of abstracts that repeat the same disease (and its abbreviation) many times.

### `class_distribution.png` — class imbalance
At token level, **91.8% of tokens are `O`**, 3.7% `B-Disease` and 4.5% `I-Disease`. Token accuracy is therefore meaningless (an all-`O` model scores ~92%), which is why we report **entity-level precision/recall/F1** (seqeval-style). The right panel shows the four annotation sub-types are distributed similarly across splits. CompositeMention is very rare (170 total, only 20 in test) but structurally hard, because one span covers two diseases (*breast and ovarian cancer*).

### `train_test_overlap.png` — generalisation challenge (extra plot)
Only **62.3% of test mentions have an exact string match in the training set**. In other words, 37.7% of test mentions (and 58.4% of unique test strings) were never seen during training, and 33% of test concepts never appear in train. Overlap is highest for Modifiers (frequent, repeated terms like *breast cancer*) and lowest for CompositeMentions. This plot motivates the project's focus on **domain-specific pretraining (BioBERT/PubMedBERT)**: biomedical vocabulary learned during pretraining should help with unseen disease names.

## 4. Key challenges in the data (for the report)

The NCBI Disease Corpus is small (793 abstracts, about 5k training mentions) and heavily imbalanced: over 90% of tokens are non-entities, so models must be evaluated with entity-level precision, recall and F1 rather than accuracy. The entity vocabulary is long-tailed. Most unique disease strings appear only once, and over a third of test mentions never occur in training. Good performance therefore depends on generalising from context and sub-word morphology (e.g. *-oma*, *-itis*, *-dystrophy*) rather than memorising names, which is the main argument for biomedical pretraining. Abbreviations such as *DM*, *APC* and *WAS* are among the most frequent mentions, yet many are ambiguous with gene names or ordinary words, which suggests a cased tokenizer is preferable.

The annotation scheme adds difficulty at the span level. Mentions range from one to 22 tokens and frequently contain parentheses, enzyme codes and hyphenation, so boundary errors are expected to be a major error category. Composite mentions (*breast and ovarian cancer*) cannot be represented perfectly with flat BIO tags. The distinction between `Modifier`, `DiseaseClass` and `SpecificDisease` is context-dependent: 269 mention strings receive more than one type in different places. This does not affect single-class NER but would matter for fine-grained typing. Finally, several abstracts exceed BERT's 512-subword limit, so preprocessing must split documents into sentences or windows, and predictions must be mapped back from sub-word tokens to words before evaluation.

