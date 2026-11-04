This folder runs disease NER using the team's NCBI-trained BioBERT. The full checkpoint is in models/biobert_biored_export. A complete Git LFS clone can also provide the model in the original BioBERT folder.

Use Python 3.11. From the project root, set up the environment and try a sentence:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --use-feature=truststore torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install --use-feature=truststore -r NER_Integration/requirements-lock.txt
.\.venv\Scripts\python.exe NER_Integration/ner_inference.py --text "The patient has lung cancer."
```

The output contains disease text, start, end and confidence. Positions start at 0 and end is excluded, so text[start:end] gives the entity text. Confidence is a model score, not a guarantee.

To regenerate the examples and check NCBI development data:

```powershell
.\.venv\Scripts\python.exe NER_Integration/run_team_integration.py --evaluate dev
```

ner_examples.json and ner_examples.team.json contain the 18 real team-model examples, with 24 disease mentions. re_inputs.team.json contains their RE handoff. The earlier public examples are in ner_examples.public.json. The code-only ZIP needs full weights; the ZIP containing the team model is ready for offline inference after installing dependencies.

All 43 checks passed. Development F1 is 86.03% and test F1 is 89.01%. Details are in validation_report.team.json, ncbi_dev_evaluation.json and ncbi_test_evaluation.json. Run the tests with the environment's Python using -m pytest NER_Integration/tests -q.

For Python integration, load DiseaseNER once and call predict(text). to_re_input() validates the disease payload. to_re_notebook_input() converts it to the teammate's RE function format and accepts supplied chemical spans. Live RE still needs the trained RE checkpoint and chemical entities. PubMedBERT weights are not included in the checked repositories.
