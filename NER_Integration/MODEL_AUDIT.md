The supplied ZIP contains the PubMedBERT seed42 export from `pubmedbert_ce_s42_saved` in the training notebook. The uncased tokenizer and all model weights loaded on CPU. The seed2 metrics in the repository refer to a separate run whose weights are still unavailable.

PubMedBERT scored 86.59% F1 on NCBI development data. On the 940 test sentences it scored 84.37% precision, 88.85% recall and 86.56% F1, matching the notebook export. The earlier BioBERT scored 86.03% development F1 and 89.01% test F1. Model selection uses development F1, so PubMedBERT is now the default when available.

All 43 integration checks passed. The 18 examples produced 25 disease mentions and gave identical results on an offline rerun. The RE handoff was checked. Full RE inference still needs its own model and chemical entities.
