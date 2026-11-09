This folder extracts disease mentions. PubMedBERT seed42 is the default when its weights are available. Use `--team-model biobert_biored_export` to run the earlier BioBERT demo.

Use Python 3.11. Set up the environment from the project root.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --use-feature=truststore torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install --use-feature=truststore -r NER_Integration/requirements-lock.txt
```

Extract `pubmedbert_ncbi_seed42.zip` separately. Set `--source` to the folder containing `config.json` and `model.safetensors`. The import checks the weight hash and copies the files into `NER_Integration/models/pubmedbert_ncbi_seed42`.

```powershell
.\.venv\Scripts\python.exe NER_Integration/prepare_team_checkpoint.py --team-model pubmedbert_ncbi_seed42 --source "C:\path\to\extracted\pubmedbert_ncbi_seed42"
.\.venv\Scripts\python.exe NER_Integration/ner_inference.py --team-model pubmedbert_ncbi_seed42 --local-files-only --text "The patient was diagnosed with lung cancer."
```

Each result gives the disease text, start and end positions, and a model confidence score. `text[start:end]` gives the entity text.

To repeat the NCBI test evaluation, run this from the full project.

```powershell
.\.venv\Scripts\python.exe NER_Integration/evaluate_checkpoint.py --team-model pubmedbert_ncbi_seed42 --split test --output pubmedbert_seed42_test.json
```

`ner_examples.json` has 18 PubMedBERT examples with 25 mentions. `validation_report.json` records the reproduced scores. Earlier BioBERT examples and scores are in `results/biobert_biored_export`.

For Python integration, load `DiseaseNER` once and call `predict(text)`. `to_re_notebook_input()` converts its output for RE and accepts supplied chemical spans. `re_inputs.team.json` contains the prepared handoff. Full RE inference still needs chemical entities and the trained RE model.
