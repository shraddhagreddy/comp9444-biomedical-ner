# Domain adaptation: NCBI Disease → BC5CDR Disease

Code: `DomainAdaptation/domain_adaptation.ipynb`. All predictions and metrics are in this folder.

## Setup
- Base model: PubMedBERT (`microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext`).
- Fine-tuning is the same as our existing runs: lr 3e-5, batch 16, 4 epochs, max length 256, weight decay 0.01, best epoch chosen on the dev set of the training data, seeds 42 / 1 / 2.
- BC5CDR test (4,988 sentences, 4,420 disease mentions) is the same data as our earlier zero-shot evaluation (`CrossDataset/`). It was **only** used for final evaluation, never for training, MLM, thresholds or model selection.
- MLM adaptation: 15% masking, lr 5e-5, batch 16, 5 epochs, max length 256, on 9,501 unlabelled sentences (BC5CDR train + dev text). The control uses NCBI train text repeated to the same 9,501 sentences.
- Scores are entity-level (exact match), mean ± std over 3 seeds. No sentence was longer than 256 sub-word tokens, so nothing was cut off.

## Main results

| Method | NCBI test F1 | BC5CDR test P | BC5CDR test R | BC5CDR test F1 |
|---|---|---|---|---|
| Baseline (NCBI fine-tune) | 0.861 ± 0.004 | 0.704 ± 0.023 | 0.666 ± 0.031 | 0.684 ± 0.008 |
| MLM on BC5CDR text + NCBI fine-tune | 0.870 ± 0.005 | 0.722 ± 0.005 | 0.667 ± 0.012 | 0.693 ± 0.006 |
| MLM on NCBI text + NCBI fine-tune (control) | 0.864 ± 0.001 | 0.714 ± 0.011 | 0.678 ± 0.001 | 0.695 ± 0.005 |
| Pseudo-labels + NCBI | **0.875 ± 0.004** | 0.723 ± 0.017 | 0.671 ± 0.003 | **0.696 ± 0.007** |
| MLM-BC5CDR + pseudo-labels | 0.874 ± 0.002 | 0.719 ± 0.014 | 0.670 ± 0.006 | 0.694 ± 0.008 |
| Oracle (BC5CDR fine-tune) | 0.713 ± 0.027 | 0.831 ± 0.013 | 0.862 ± 0.011 | 0.846 ± 0.001 |

Change in F1 compared with the baseline **of the same seed**:

| Method | NCBI test | BC5CDR test | Gap closed on BC5CDR |
|---|---|---|---|
| MLM on BC5CDR text | +0.009 (3/3 seeds better) | +0.010 (3/3) | 5.9% |
| MLM on NCBI text (control) | +0.003 (2/3) | +0.012 (3/3) | 7.3% |
| Pseudo-labels | +0.014 (3/3) | +0.012 (3/3) | 7.5% |
| MLM-BC5CDR + pseudo-labels | +0.014 (3/3) | +0.010 (3/3) | 6.2% |

"Gap closed" = (method − baseline) / (oracle − baseline) on BC5CDR F1. The zero-shot baseline (0.684) matches our earlier zero-shot result (0.688), so the setup is consistent.

## LoRA models (zero-shot on BC5CDR)

| Model | Trained parameters | NCBI test F1 | BC5CDR test F1 | Drop |
|---|---|---|---|---|
| Full fine-tune PubMedBERT | 100% | 0.861 ± 0.004 | 0.684 ± 0.008 | 0.177 |
| LoRA PubMedBERT (r=8) | 0.27% | 0.863 ± 0.005 | 0.688 ± 0.008 | 0.175 |
| LoRA Qwen2.5-0.5B (r=16) | 0.44% | 0.681 ± 0.003 | 0.542 ± 0.001 | 0.139 |

## Error and vocabulary analysis

**Vocabulary shift.** 88.8% of BC5CDR test mentions never appear (as exact text) in NCBI training mentions, and 42% of the words inside BC5CDR disease mentions are not in the NCBI training vocabulary at all. In NCBI's own test set only 38% of mentions were unseen.

| BC5CDR test (F1) | Seen in NCBI train (495 mentions) | Unseen (3,925 mentions) |
|---|---|---|
| Baseline | 0.777 ± 0.011 | 0.673 ± 0.008 |
| MLM-BC5CDR | 0.781 ± 0.006 | 0.683 ± 0.006 |
| MLM-NCBI (control) | 0.784 ± 0.007 | 0.685 ± 0.005 |
| Oracle | 0.927 ± 0.004 | 0.836 ± 0.002 |

**Error types** (BC5CDR test, average over 3 seeds, 4,420 gold mentions):

| Method | Correct | Boundary | Missed | False positive |
|---|---|---|---|---|
| Baseline | 2,946 | 759 | 716 | 522 |
| MLM-BC5CDR | 2,948 | 691 | 781 | 463 |
| MLM-NCBI | 2,997 | 704 | 719 | 519 |
| Oracle | 3,809 | 377 | 234 | 386 |

**Examples** (seed 42, `examples_bc5.csv`):
- Fixed by MLM-BC5CDR: "anxiety and depression" was predicted as one span by the baseline, but BC5CDR labels "anxiety" and "depression" separately. "Drug-induced hepatotoxicity" became "hepatotoxicity", and "psychotic" became "psychotic symptoms".
- Still wrong (boundary): "methamphetamine psychosis" vs gold "psychosis", and "stress ulcers" vs gold "ulcers".
- Still wrong (missed): "pain", a symptom that BC5CDR labels as a disease but NCBI usually does not.
- Still wrong (false positive): "sodium and volume depletion", "methamphetamine-dependent".

## Key findings

1. **There is a large transfer gap, and most of it is not fixed by unsupervised adaptation.** PubMedBERT drops from 0.861 F1 on NCBI to 0.684 on BC5CDR, while a model trained on BC5CDR labels reaches 0.846. All our adaptation methods closed only about 6-8% of this gap (about +1 F1 point).

2. **MLM on BC5CDR text did not beat the control.** MLM on BC5CDR text improved BC5CDR F1 by +0.010 for every seed, but MLM on the same amount of NCBI text improved it by +0.012. So the small gain comes from extra MLM training in general, not from seeing BC5CDR-style text. This is not surprising, because PubMedBERT was already pretrained on PubMed abstracts, which is the same kind of text as BC5CDR.

3. **Pseudo-labelling gave the best results on both test sets**: NCBI 0.875 (+0.014) and BC5CDR 0.696 (+0.012), better than the baseline for every seed. It helped NCBI as much as BC5CDR, so it seems to work more like extra (noisy) training data than like true domain adaptation. As a check (not used for training or selection), the kept pseudo-labels have F1 0.745 against the BC5CDR training labels. 3,678 of 4,753 sentences passed the 0.9 threshold. Combining MLM and pseudo-labels did not add anything.

4. **Different annotation rules explain a large part of the gap.** The examples show BC5CDR labels symptoms such as "pain", splits coordinated mentions ("anxiety" and "depression" separately), and leaves out the cause of a disease ("psychosis", not "methamphetamine psychosis"). A model trained only on NCBI cannot learn these rules from unlabelled text, which is why only the oracle reduces boundary and missed errors a lot (boundary 759 → 377, missed 716 → 234). MLM-BC5CDR mainly changed the error mix: fewer boundary errors and false positives, but more missed mentions.

5. **LoRA transfers as well as full fine-tuning.** LoRA PubMedBERT trains only 0.27% of the parameters but matches full fine-tuning on both NCBI (0.863) and BC5CDR (0.688), with the same drop. Qwen2.5-0.5B is much weaker on both (0.681 and 0.542). Its drop is smaller, but only because it starts from a much lower score. The NCBI scores match our PEFT experiment (0.863 and 0.684), which confirms the saved LoRA models loaded correctly.

6. **Unseen mentions are the main problem.** On BC5CDR, F1 is about 0.10 lower for mentions not seen in NCBI training. MLM adaptation improved unseen F1 by only about 0.01.

## Limitations
- Only 3 seeds, and most improvements (about +0.01 F1) are similar in size to the seed-to-seed variation. They were consistent across all 3 seeds, but this is still weak evidence.
- One set of MLM settings (5 epochs, lr 5e-5) was tried. Longer or different MLM training was not explored.
- The pseudo-label threshold (0.9) was fixed in advance and not tuned.
- Exact-match evaluation counts annotation-rule differences (e.g. "methamphetamine psychosis" vs "psychosis") as full errors, so it underestimates how many diseases the models actually find.
