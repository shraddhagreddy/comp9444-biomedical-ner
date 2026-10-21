I checked the BioBERT and PubMedBERT files in the original project ZIP. The training notebooks, results and saved predictions are there, but the trained model weights are missing.

Based on the saved validation results, the preferred model is PubMedBERT with learning rate 3e-5 and seed 2 (pubmedbert_lr3e-5_s2). Its validation F1 is 0.8789. BioBERT has a higher reported test score, but the selection uses validation results. The chosen checkpoint could not be loaded because it was not supplied.

The PubMedBERT notebook saves checkpoints under /content/runs/pubmedbert_lr3e-5_s2 in Colab. Other notebooks also refer to biobert_ncbi_seed42 and pubmedbert_ncbi_seed42 under /content/drive/MyDrive/9444_ckpts. None of these model folders are in the ZIP. A working export needs the weights, config and tokenizer files.

Some numbers in the PubMedBERT README and later notebook outputs differ from the saved JSON files. I used the saved JSON files for the comparison. Recounting the nine available prediction CSVs gave the same test scores as their matching JSON files.

To test the inference code, I used the public NCBI-trained model ugaray96/biobert_ncbi_disease_ner. It loaded successfully and produced the 18 examples in ner_examples.json. These are public-model results, not results from the team's missing checkpoint. The model version is saved in model_manifest.json.

All 27 automated tests passed, and an offline rerun reproduced the example outputs. The team's training and benchmark results were not rerun. Once the correct checkpoint is shared, it still needs to be loaded and used to generate the team predictions. The detailed records are in model_audit.json and validation_report.json.
