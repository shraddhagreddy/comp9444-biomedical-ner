## Project Architecture

```mermaid
flowchart TD
    A["Biomedical corpora: NCBI Disease / BC5CDR"] --> B["Preprocessing: BIO labels and tokenisation"]
    B --> C["Classical NER: SVM / LightGBM"]
    B --> D["Transformer NER: BERT / BioBERT / PubMedBERT"]
    D --> E["Additional experiments: weighted loss / LoRA"]
    C --> F["NER evaluation: entity-level P/R/F1"]
    D --> F
    E --> F
    F --> G["Cross-dataset testing: BC5CDR"]
    G --> H["NER error analysis"]
    A --> I["BC5CDR gold chemical and disease annotations"]
    I --> J["Same-sentence candidate generation"]
    J --> K["BiomedBERT CID relation classifier"]
    K --> L["RE evaluation and error analysis"]
    A --> M["Biomedical abstracts and 20 manual QA questions"]
    M --> N["BioBERT-SQuAD extractive QA"]
    N --> O["QA Exact Match / token F1 / error analysis"]
```

**Scope:** The RE benchmark uses gold BC5CDR entities, not NER-predicted entities. QA is evaluated separately on 20 manually annotated questions. The saved-output integration notebook is a component demonstration, not a verified live end-to-end benchmark.
