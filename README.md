# Small model, large model: how far does a local classifier agree?

Code to run an experiment on **your own documents**: can a small local embedding model, with no training run, agree with a large cloud
model's labels well enough to handle the easy cases and flag the doubtful ones?

Documents are sorted into six broad categories:

1. Money
2. Jobs and workplace
3. Health and safety
4. Computing
5. Public administration and services
6. Knowledge and culture

A large cloud model (the "teacher") labels your documents from the written category definitions in `common.py`. A small multilingual
embedding model (`intfloat/multilingual-e5-small`, about 132 MB, CPU only) is the "student": it builds one centre per category from the
labelled documents and answers with the nearest centre. The code measures how often the student agrees with the teacher, how that changes
when the student may say "I am not sure", how simpler and more elaborate alternatives compare, how reading more of each document
changes it, and how a clustering algorithm that sees no labels divides the same documents.

Agreement with the teacher is not accuracy: the teacher's labels are the reference, not independent ground truth.

**This repository contains code only.** No documents, labels or results are included: you bring your own.

## Disclaimer: what this is and what it is not

**What it does.** It runs a research experiment on documents and labels that you supply: it compares a small local embedding model with the
labels from a large model you choose, measures how often they agree, how that changes when the small model is allowed to say it is unsure,
how reading more of each document changes it, how simple alternatives compare, and how a clustering method divides the same documents.
It also gives an illustrative cost estimate in tokens.

**What it does not do.**

- It is not a product or a production system, and it has not been validated for production use.
- It makes no claim about accuracy. "Agreement" means agreement with the labels you supply; those labels come from a model or a person and are
  not ground truth. Results depend on your documents, your labels and your category definitions.
- It includes no documents, labels or results. Numbers published elsewhere by the author came from the author's own documents and labels and
  cannot be reproduced from this repository.
- It is not tested on confidential, personal or regulated data, and it is not a data-protection, security, legal, financial or professional
  tool or advice. Anything you do with it is your own responsibility, including compliance with law and your organisation's policies.
- Obtaining labels from a large model usually means sending your documents to a third-party service. That is your decision: check the
  provider's terms and your obligations before you do it. The code itself sends no document text anywhere; the first run downloads the
  embedding model from Hugging Face.
- The cost estimate uses example list prices typed into the file. They are illustrative, will be out of date, and are not a quote or a forecast.
- Third-party models, libraries and documents keep their own licences. Check them before relying on or redistributing them.

**AI assistance.** This code was written with the assistance of AI tools. It has been run on the author's own data, but it has not been independently reviewed or audited, and it may contain errors. Read and test it before you rely on it.

This is a personal project. The code, the results and any article about them are the author's own views and work, are not affiliated with or
endorsed by any employer, client or other organisation, and use no confidential or proprietary information of any organisation.

The software is provided "as is", without warranty of any kind (see `LICENSE`).

## Bring your own documents and labels

1. Put your files in a folder (PDF, Word, text, HTML...). Point `TSC_DOCUMENTS` at it (default `./documents`).
2. Copy `data/documents.template.csv` to `data/documents.csv` and list your files:

   | column | meaning |
   |---|---|
   | `id` | a unique short id |
   | `file` | the file's path inside the documents folder |
   | `family` | the source (publisher, author, department). Documents with the same family are never split between training and test. Leave it empty to treat every document as its own family |
   | `part` | optional: `development` (cross-validated; the default) or `new` (scored once, by a model trained on all development documents). Use `new` for a held-out batch from sources you did not use in development |

3. Copy `data/labels.template.csv` to `data/labels.csv`: one `id,label` row per document, the label being exactly one of the six names above.
   Get the labels from your own large model: give it the category definitions in `common.py`, show it **no examples**, label each
   document in a fresh session, and do not show it the student's answers. Keep the labels out of any public repository if they are not yours to share.
4. Optional: `data/human_labels.csv` (`id,label`), your own labels for a sample of the documents, to compare both models with a person (`compare_human.py`).
5. Optional: a second set of labels from another model, in `data/second_labels.csv`, to measure how often two large models agree.

The code validates both files before doing anything and tells you what is wrong. With a few hundred documents and at least a few dozen
source families the cross-validation is meaningful; with fewer, treat every number as an illustration.

## Check the installation first (synthetic data)

```
uv sync
uv run python make_demo.py
```

Then run the commands in the docstring of `make_demo.py` (they point the code at `demo/`). The demo texts are generated from word lists and
labelled with the category they were generated from. They are not real documents, so the numbers mean nothing; they only show that the
pipeline runs and produces its files and figures.

## What is here

| File | What it does |
|---|---|
| `common.py` | the category definitions, loading and checking your files, text extraction, folds, intervals |
| `embed.py` | the embedding model, with a cache on disk |
| `models.py` | the student and the comparison models |
| `run_experiments.py` | agreement on the development documents, on the new documents (if any) and on all documents; `--pieces N` sets how many text pieces are read per document |
| `compare_pieces.py` | two settings of `--pieces` compared document by document |
| `error_analysis.py` | which categories the student confuses |
| `extra_checks.py` | learning curve; effect of training on documents of the same kind as the new ones |
| `estimate_cost.py` | tokens per document and the cost of sending every document whole to one mid-priced model |
| `compare_human.py` | how often the large and small models agree with your own labels on a sample (needs `data/human_labels.csv`) |
| `compare_routing.py` | student alone, large model alone and the routed system (student when confident, large model when doubtful), against a second model's or your own labels |
| `compare_labellers.py` | how often two sets of large-model labels agree (needs `data/second_labels.csv`) |
| `run_clusters.py` | clustering without labels: silhouette, adjusted Rand index, stability under resampling, a 2-D map |
| `make_figures.py` | recreates every figure from `results/` |
| `make_demo.py` | writes a small synthetic example for checking the installation |
| `pyproject.toml`, `uv.lock` | the environment (uv) |

Figures written to `figures/`: `fig1_map` (documents laid out by text), `fig2_stability`, `fig3_where_categories_land`, `fig4_agreement`,
`fig5_confidence_flag`, `fig6_reading_more` (two `--pieces` settings), `fig7_category_flow` (categories to text groups) and
`fig8_error_wheel` (which categories the student confuses) and `fig9_routing` (small model alone, routed, large model alone; run `compare_routing.py` first).

## Run it

Needs [uv](https://docs.astral.sh/uv/) and Python 3.12 or later (uv fetches one if needed). The first run downloads the embedding model from Hugging Face.

```
uv sync                                  # creates .venv from pyproject.toml and uv.lock
uv run python run_experiments.py         # 16 pieces per document -> results/pieces16/
uv run python run_experiments.py --pieces 64   # optional: 64 pieces per document -> results/pieces64/
uv run python compare_pieces.py          # optional: the two settings compared
uv run python run_clusters.py            # clustering -> results/clusters/
uv run python error_analysis.py
uv run python extra_checks.py
uv run python estimate_cost.py
uv run python make_figures.py            # figures -> figures/
uv run python compare_human.py           # optional: needs data/human_labels.csv
uv run python compare_routing.py         # optional: needs data/second_labels.csv or data/human_labels.csv
uv run python compare_labellers.py       # optional: needs data/second_labels.csv
```

Embedding takes tens of minutes for a few hundred documents on a laptop CPU with 16 pieces per document, and several times longer with 64
(everything is cached in `work/` afterwards). Optional environment variables move the folders: `TSC_DATA` (your two CSV files, default
`./data`), `TSC_DOCUMENTS` (default `./documents`), `TSC_WORK` (caches, default `./work`), `TSC_RESULTS` and `TSC_FIGURES`.

## What the runs measure

**Development.** Five-fold cross-validation in which whole source families are held out together, so a source never appears in both
training and test.

**New** (only if you use `part = new`). The student is trained on all development documents and scored once on the new ones.

**All.** Five repeats of five-fold family-grouped cross-validation; each document's score is the share of the five repeats it was
answered correctly.

**Models.**

- `student`: the nearest-centre small model. Up to 16 pieces of 1,000 characters (`--pieces`), spread from the start to the end of each document, are embedded and averaged;
  the document's 30 most distinctive words (TF-IDF fitted on the training documents only) are embedded and added; the average vector of the document's language is subtracted; each
  category is the unit mean of its training vectors; the highest cosine wins.
- `logistic`: logistic regression on the same vectors, trained on single text pieces.
- `two_step`: two steps, "Public administration and services or not", then the other five.
- `logistic_plus`: logistic regression with three additions: the text the teacher was shown, the written category descriptions, and a word-frequency model.
- `keywords`: hand-written English and Italian keyword lists (in `common.py`; edit them for your languages). `commonest`: always the commonest training label; when two labels tie, the one that sorts first is used, and the baseline depends on that choice.

**Confidence flag.** The student's margin is the top cosine minus the second. A margin under 0.10 marks an answer as doubtful. The 0.10
limit is a constant in `run_experiments.py`: set it before you look at results on your own data, not after.

**Intervals.** 95% Wilson intervals on the number of agreeing documents; `compare_pieces.py` uses paired differences with intervals that
resample whole source families, and exact McNemar tests.

## Notes and limits

- The student's language detection and the keyword baseline know English and Italian only.
- The teacher's labels are the reference. The teacher itself is a model, and where category definitions overlap there is no single right answer.
- One embedding model, one task and a limited set of methods. Small differences between methods are within noise.
- `estimate_cost.py` uses list prices typed into the file as an example (dollars per million tokens). Check them against your provider's current price list before using any figure.

## Licence

The code is released under the MIT licence (see `LICENSE`). Your documents and labels stay yours and are not part of this repository.
