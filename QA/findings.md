# QA findings (Sudeep)

**Model:** `dmis-lab/biobert-base-cased-v1.1-squad` (BioBERT fine-tuned on SQuAD, no extra training)
**Test:** 20 hand-written questions about 8 abstracts from the NCBI Disease test set

## Results

| Metric | Score |
|---|---|
| Exact Match | 65.0% |
| Token F1 | 86.3% |
| Correct / partially correct / incorrect | 13 / 6 / 1 |

| Question type | Questions | Exact Match | Token F1 |
|---|---|---|---|
| Number | 6 | 83.3% | 94.4% |
| Explanation | 4 | 75.0% | 95.8% |
| Factoid | 10 | 50.0% | 77.7% |

## Examples

| Result | Question | Reference | Predicted |
|---|---|---|---|
| Correct | Which infection had the C9-deficient patients suffered from? | meningococcal meningitis | meningococcal meningitis |
| Correct | What does the C3804A mutation do? | abolishes POMC translation | abolishes POMC translation |
| Partially correct | To which chromosome region was the PDS gene mapped? | chromosome 7q22-q31. 1 | 7q22-q31. 1 |
| Partially correct | The deficiency of which enzyme causes aspartylglucosaminuria? | lysosomal enzyme aspartylglucosaminidase | aspartylglucosaminidase |
| Incorrect | How is Wolfram syndrome inherited? | autosomal recessive | mutated |

## What we found

The model found the right part of the abstract for 19 of the 20 questions. Token F1 (86%) is much higher than Exact Match (65%) because all 6 partially correct answers have the same pattern: the model's answer is **too short**. It leaves out a word at the start, like "chromosome", "codon", "lysosomal enzyme" or "a putative". The core answer is still right in every case, so these are mostly boundary differences, not real mistakes. This is similar to what we saw in the NER error analysis, where span boundaries were also the main source of errors.

The only wrong answer was "How is Wolfram syndrome inherited?". The abstract says "an autosomal recessive neurodegenerative disorder" and never uses the word "inherited", so the model could not match the question to the answer. Its confidence for this answer was very low (0.015), much lower than for any correct answer. So the confidence score could be used to flag answers that are probably wrong.

Number and explanation questions did best. Factoid questions were hardest because they often have optional extra words, which makes exact matching strict.

## Limitations
- Only 20 questions, so the scores are a rough picture, not a precise measurement.
- The reference answers were written by one person. For some questions, a shorter answer like "7q22-q31. 1" is also a fair answer.
- Every answer is in the abstract, so this tests reading comprehension, not medical knowledge.
