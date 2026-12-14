# Chopper as a pre-filter for MedExtractor Liquid

[MedExtractor Liquid](https://huggingface.co/lion-ai/medextractor-liquid) extracts structured fields from clinical text, but it reads at most 2,048 tokens. Discharge summaries are often much longer. This repository tests whether [Chopper](https://github.com/wiiiktor/chopper_demo) (`pip install chopper-rag`) can choose what MedExtractor reads: for each field, Chopper picks the relevant sentences from the whole note, and MedExtractor reads only those sentences.

## Data

`data/notes60.jsonl` contains 60 synthetic English discharge summaries.

- **Notes:** each note is about 8,500 tokens long and has 14 sections.
- **Gold values:** the code draws each field's value at random. An LLM (`gpt-5.6-luna`) writes each section around the values it was given. A note is kept only if every value appears verbatim in its section, so the gold values are exact.
- **Distractors:** each note contains planted traps:
  - a relative's cancer;
  - an older ejection fraction;
  - admission medications next to the discharge medications.
- **Fields:** 12 fields, including admission date, allergy, ejection fraction, procedure, stopped drugs, discharge diagnosis, discharge drugs, a dose, follow-up date, and the patient's (absent) cancer.

## Methods compared

| Method | What MedExtractor reads |
|---|---|
| `trunc` | the first 2,048 tokens (default behaviour) |
| `split` | chunks of ≤1,500 tokens along section borders; per-field results are merged |
| `bm25_field` / `dense_field` | top-6 sentences per field (BM25 / bge-small-en-v1.5) |
| `chop_field_csN` | Chopper base (0.31B) chops for each field, widened by N sentences |
| `chop_small_cs1` | Chopper small (0.14B) chops, widened by 1 sentence |
| `chop_budget` | one pass: chops pooled across fields up to 1,800 tokens |
| `oracle` | the section that holds the fact |

## Results

Accuracy is the field-level accuracy over all 60 notes (list fields are scored by F1). Tokens is the number of tokens MedExtractor reads per note. Full numbers, per-field scores and bootstrap confidence intervals are in `results/`.

| Method | Normal notes (~8.5k tok): accuracy | Tokens | Long notes (~17k tok): accuracy | Tokens |
|---|---|---|---|---|
| trunc | 0.303 | 2,048 | 0.212 | 2,048 |
| split | 0.921 | 8,536 | **0.617** | 17,108 |
| bm25_field | 0.883 | 1,643 | 0.537 | 1,598 |
| dense_field | 0.908 | 1,645 | 0.552 | 1,516 |
| chop_field_cs0 | 0.917 | 4,101 | 0.522 | 8,521 |
| chop_field_cs1 | 0.908 | 6,317 | 0.536 | 13,578 |
| **chop_small_cs1** | **0.952** | 4,181 | 0.586 | 9,088 |
| chop_budget | 0.690 | 1,516 | 0.483 | 1,587 |
| oracle | 0.935 | – | 0.935 | – |

**Long notes:** each note gets *another* patient's summary inserted before or after it, labelled as a prior admission from 2023. That roughly doubles its length and adds a second set of plausible values.

What the numbers show:

- **Normal notes:** the small Chopper is the best method here. It reads about half the tokens that splitting reads. The confidence intervals in `results/` compare only Chopper base (cs1) with the other methods, not the small Chopper, so treat the gap over splitting as a hint, not a proven result.
- **Long notes:** every method fails, because none of them tells the current admission from the prior one. A Chopper trained on clinical notes, with questions about a specific admission, is the obvious next step.

## Reproduce

```bash
pip install chopper-rag bm25s sentence-transformers transformers torch openai
export OPENAI_API_KEY=...                       # only for generating new notes
python gen_notes.py data/my_notes.jsonl 60      # optional: new notes
python eval_suite.py data/notes60.jsonl results/suite60.json
python eval_suite.py data/notes60.jsonl results/suite60_long.json long
```

`eval_prefilter.py` holds the field definitions and scoring, plus an earlier set of arms (`results/res60.json`). Set `MEDEXT_MODEL` to use a local copy of the model. On one RTX 3090 a suite run takes about 10 minutes (normal notes) or 25 minutes (long notes).

The notes are synthetic and contain no real patient data. MedExtractor Liquid has its own non-commercial licence and is not included here.
