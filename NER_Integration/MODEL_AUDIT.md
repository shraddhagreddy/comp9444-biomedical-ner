The full BioBERT weights were found in the GitHub Desktop clone. They match the repository's recorded file hash. The integration uses BioBERT/BioBERT_BIORED/best_model, whose training metadata says NCBI Disease. It had the highest validation score among the three available BioBERT exports. Test scores were not used to choose it.

The model loaded with no missing or unexpected weights. The 18 examples produced 24 disease mentions, and an offline rerun gave identical spans and scores. Actual NCBI development F1 is 86.03% and test F1 is 89.01%. Disease text lists matched the saved CSV for all 940 test sentences. All 43 automated checks passed.

PubMedBERT has training code and scores, but no trained weights in either checked repository. Its notebook exports a model to the training owner's Colab Drive. Loading the base PubMedBERT model would not recover that trained checkpoint.

The RE notebook does not save a trained checkpoint. Its inference function depends on the model kept in the training session. The input adapter was tested, but full RE inference needs exported model/tokenizer files and chemical spans. These files are missing from the checked repositories. Model training and a full NER/RE/QA pipeline were not rerun.
