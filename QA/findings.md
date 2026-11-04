# QA findings (Sudeep)

**Model:** `dmis-lab/biobert-base-cased-v1.1-squad` (BioBERT fine-tuned on SQuAD, no extra training)
**Test:** 50 hand-written questions about 18 abstracts from the NCBI Disease test set

## Results

| Metric | Score |
|---|---|
| Exact Match | 66.0% |
| Token F1 | 83.7% |
| Correct / partially correct / incorrect | 33 / 13 / 4 |

| Question type | Questions | Exact Match | Token F1 |
|---|---|---|---|
| Number | 15 | 80.0% | 95.5% |
| Explanation | 8 | 62.5% | 84.6% |
| Factoid | 27 | 59.3% | 76.8% |

## Examples

| Result | Question | Reference | Predicted |
|---|---|---|---|
| Correct | Which infection had the C9-deficient patients suffered from? | meningococcal meningitis | meningococcal meningitis |
| Correct | How does HFE affect the transferrin receptor? | reduces its affinity for iron-loaded transferrin | reduces its affinity for iron-loaded transferrin |
| Partially correct | To which chromosome region was the PDS gene mapped? | chromosome 7q22-q31. 1 | 7q22-q31. 1 |
| Partially correct | What causes myotonic dystrophy? | a CTG expansion in the 3 untranslated region of the DM gene | a CTG expansion |
| Partially correct | To which canine chromosome region did the clone containing ATP7B map? | CFA22q11 | CFA22q11 and CFA10q26 |
| Incorrect (but right meaning) | Which treatment was given to patients 1 and 4? | Lorenzos Oil | Oleic and erucic acids |
| Incorrect | How is Wolfram syndrome inherited? | autosomal recessive | mutated |

## What we found

**1. Most mistakes are about where the answer starts and ends.** 11 of the 13 partially correct answers are too short. The model drops a word at the start, like "chromosome", "codon" or "exon" ("5" instead of "exon 5"), or it stops early on long explanation answers ("two stages" instead of "expansion occurs in two stages"). The other 2 are too long: the model also included a second item ("CFA22q11 and CFA10q26"). This is why token F1 (84%) is much higher than Exact Match (66%). It is the same kind of boundary problem we found in the NER error analysis.

**2. Three of the four "incorrect" answers are actually right.** The metrics only check the words, not the meaning:
- "delGAG291" vs "delGAG 291": the same mutation, written with and without a space (the abstract uses both).
- "Oleic and erucic acids" vs "Lorenzos Oil": the abstract says "Oleic and erucic acids (Lorenzos Oil)", so both names refer to the same treatment.
- "cTNT)" vs "human cardiac troponin T": the model picked the abbreviation instead of the full name (plus a stray bracket).

Only one answer is really wrong: "How is Wolfram syndrome inherited?" → "mutated". The abstract says "autosomal recessive" but never uses the word "inherited", so the model could not connect the question to the answer. If we count meaning instead of exact words, the model gets 49 of 50 questions at least partly right.

**3. Number questions are easiest, factoid questions are hardest.** Numbers have a clear, short answer. Factoid answers often have optional extra words ("exon 5" vs "5", "DM striated muscle" vs "striated muscle"), so exact matching is strict on them.

**4. Confidence is not a reliable warning sign.** The one truly wrong answer had very low confidence (0.015), but some of the "incorrect" and partial answers had high confidence (0.94 for "delGAG291"). So low confidence can flag some bad answers, but high confidence does not guarantee an exact match. A few confidence values are above 1 (up to 1.42). This is probably because the pipeline adds up the scores when the same answer appears more than once in the abstract, so confidence should be treated as a relative score, not a probability.

## Limitations
- 50 questions is still a small test set, so the scores are a rough picture.
- The reference answers were written by one person. For several questions, a shorter or differently worded answer is also fair, so Exact Match underestimates how well the model really does.
- Every answer is in the abstract, so this tests reading comprehension, not medical knowledge.
