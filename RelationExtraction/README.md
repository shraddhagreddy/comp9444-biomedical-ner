The goal
Read a medical abstract and find statements like “this drug caused this disease”. The output is triples such as Famotidine → causes → delirium.

Step 1: Picking the data
Your team’s main dataset (NCBI) only labels diseases. It has no drugs and no “causes” links, so it can’t teach relation extraction. So we used BC5CDR, which has abstracts where experts marked chemicals, diseases, and which chemical caused which disease. That relation is called CID (chemical-induced disease).

Step 2: Making candidate pairs
For every sentence, we paired each chemical with each disease in that sentence. Each pair is a question: “does this chemical cause this disease?”

We marked the two entities in the sentence so the model knows which pair it’s judging:

In rats, [CHEM] clonidine [/CHEM] reduced [DIS] hypertensive [/DIS] blood pressure…

Each pair got a label: yes (1) if the experts said it’s a CID relation, no (0) otherwise.

Step 3: Training the model
We took BiomedBERT, a language model already pre-trained on PubMed text, and fine-tuned it as a yes/no classifier on about 4,600 training pairs. Training took about 2 minutes on the GPU. We tried 2 vs 3 epochs, and 3 was slightly better.

Step 4: Choosing a cutoff
The model outputs a probability, for example 0.83. We tested different cutoffs on the dev set and picked the one with the best F1, which was 0.5. Anything above it counts as “causes”.

Step 5: Scoring it
The experts labelled relations per abstract, not per sentence. So if any sentence said famotidine causes delirium, the whole abstract got that prediction. Then we compared against the gold answers:

Precision 0.59: of the relations we predicted, 59% were correct.
Recall 0.57: of all real relations, we found 57%.
F1 0.58: the balance of the two.

Step 6: Understanding the mistakes

Missed relations: 70% of them happened because the drug and disease were in different sentences, and our method only looks within one sentence. On relations it could actually see, the model found 81%. So the model is good, and the sentence limit is the main weakness.
Wrong predictions: usually the model confused “mentioned together” with “causes”. For example, it read bilirubin as causing seizures when bilirubin is just a lab test, or treated a drug that treats a symptom as one that causes it.

Step 7: The deliverables

relation_extraction.ipynb: the full pipeline.
re_predictions.json: every predicted triple for 500 test abstracts, next to the gold answers, plus the scores.
extract_relations(): a function that takes entity spans (like the ones Person 1 produces) and returns triples. That’s the link to the rest of your team’s pipeline.


Advantages:
- F1 0.58 is a respectable result for a straightforward sentence-level classifier with no extra tricks.
- 81% recall on the pairs it could see. The model itself is good at the decision it’s being asked to make.
- It’s confident when it’s right. Most correct triples score above 0.95, for example Famotidine → delirium at 0.99.
- Easy wins are handled reliably, such as “X-induced Y” and drug-adverse-effect case reports.

Disadvantages:
- The sentence limit is the main weakness. 323 of the 461 missed relations were in different sentences, so the model never had a chance to find them. That alone caps recall at about 0.70.
- Precision is moderate (0.59). About 4 in 10 predictions are wrong, mostly because the model reads “mentioned together” as “causes”: lab markers, treatments, co-administered drugs.
- Some “errors” are really labelling quirks, for example predicting “kidney disease” when the gold label is the more specific “acute kidney injury”.
