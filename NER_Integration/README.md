This folder contains the disease NER inference code. It takes biomedical text and returns disease names, character positions and confidence scores. The main files are ner_inference.py and ner_examples.json.

The team's BioBERT and PubMedBERT checkpoints were not included in the original ZIP. Based on the saved validation results, pubmedbert_lr3e-5_s2 is the preferred team model, but it has not been loaded or tested here. The current examples use the public NCBI-trained model ugaray96/biobert_ncbi_disease_ner. Its fixed version is recorded in model_manifest.json.

Put NER_Integration in the project root. This was tested on Windows with Python 3.11 and CPU. Run these commands in PowerShell to install the dependencies and generate the 18 examples:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r NER_Integration/requirements-lock.txt
.\.venv\Scripts\python.exe NER_Integration/ner_inference.py --public-demo --output NER_Integration/ner_examples.json
```

The first run downloads the model. To try one sentence, replace the --output option with --text "The patient has lung cancer."

When the team's trained model is available, use --model instead of --public-demo. The folder needs the model weights, config and tokenizer files:

```powershell
.\.venv\Scripts\python.exe NER_Integration/ner_inference.py --model ./checkpoints/pubmedbert_lr3e-5_s2 --local-files-only --output NER_Integration/ner_examples.team.json
```

For RE integration, load DiseaseNER once, call predict(text), then pass the result to to_re_input() in re_interface.py. Each entity has text, start, end, label, confidence and entity_id. Positions start at 0, and end is excluded, so text[start:end] gives the original entity text. Keep the original sentence unchanged. This component only finds diseases; genes and chemicals need another recognizer. Confidence is a model score, not a guarantee that the prediction is correct.

The 18 examples were actually run and produced 25 entities. All 27 automated tests passed, and an offline rerun gave the same results. These examples are a small demonstration, not an accuracy benchmark. Run tests with the environment's Python using -m pytest NER_Integration/tests -q. Further results are in validation_report.json and model_audit.json.
