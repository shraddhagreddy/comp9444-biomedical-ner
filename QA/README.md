# Biomedical Question Answering - Sudeep (Person 1)

Context-based (extractive) question answering on biomedical abstracts. The model reads a question and an abstract, and it picks the answer as a span of text from the abstract.

## Model
`dmis-lab/biobert-base-cased-v1.1-squad`: BioBERT fine-tuned for question answering on SQuAD. It is used as it is (no extra training), so this is a zero-shot test on biomedical text.

The tokenizer is loaded with `do_lower_case=False`, because BioBERT is a cased model.

## Questions
`questions.csv` has 50 questions written by hand about 18 abstracts from the NCBI Disease test set. Each reference answer is copied exactly from its abstract.

| Column | Meaning |
|---|---|
| `id` | Question number |
| `pmid` | Which abstract the question is about (the context) |
| `type` | `factoid` (a name or term), `number`, or `explanation` (a longer answer) |
| `question` | The question |
| `answer` | The reference answer |

## Metrics
- **Exact Match (EM):** 1 if the prediction is exactly the reference answer after normalising (lower case, no punctuation, no "a/an/the"), otherwise 0.
- **Token F1:** word overlap between the prediction and the reference answer. Gives partial credit.

Each answer is labelled **correct** (EM = 1), **partially correct** (EM = 0 but F1 > 0) or **incorrect** (F1 = 0).

## Files
| File | What it is |
|---|---|
| `qa_biomedical.ipynb` | All the code |
| `questions.csv` | The 20 questions and reference answers |
| `outputs/qa_predictions.csv` | Predicted answer, confidence, EM, F1 and result for every question |
| `outputs/qa_metrics.csv` | Overall EM, F1 and counts of correct / partial / incorrect |
| `findings.md` | Results, examples and what we found |

## Results
Exact Match 66.0%, token F1 83.7% (33 correct, 13 partially correct, 4 incorrect). See `findings.md`.


## How to run
1. Install the dependencies: `pip install -r requirements.txt`
2. Open `qa_biomedical.ipynb` from inside the `QA/` folder.
3. Click **Kernel -> Restart & Run All**. The first run downloads the model (about 430 MB) from Hugging Face. A GPU is not needed, and the 50 questions take a few minutes on a laptop CPU.

The notebook reads the abstracts from `../EDA/data/ncbi_disease/NCBItestset_corpus.txt`.

## Dependencies
Python 3.9 or newer, plus the packages in `requirements.txt`:

- transformers (version 4.x: version 5 removed the question-answering pipeline)
- torch (2.6 or newer, needed to load this model's weights)
- pandas
- jupyter
