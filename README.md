# Girl Math

[![CI](https://github.com/blinasopjani/Girl-math-its-basically-free/actions/workflows/ci.yml/badge.svg)](https://github.com/blinasopjani/Girl-math-its-basically-free/actions/workflows/ci.yml)
[![Live demo](https://img.shields.io/badge/live%20demo-GitHub%20Pages-ff3d8b)](https://blinasopjani.github.io/Girl-math-its-basically-free/)

**Was it really free?** An end-to-end data project built around one joke: *"if it was on sale, I made money."*

It generates a synthetic dataset, cleans it through an ETL pipeline into a SQLite
warehouse, trains a text classifier that recognises girl math excuses in plain
language, and serves it in a web app where a receipt printer stamps the verdict.

**Try it:** https://blinasopjani.github.io/Girl-math-its-basically-free/

**Headline finding:** across 5,805 simulated purchases, girl math makes **60% of real
spending disappear** (€421k real vs €169k "girl math" spend), and 64.7% of purchases
count as "free".

> All data is synthetic. No real people or purchases are involved.

![Girl Math demo: a purchase is typed, the receipt prints and gets stamped, then Albanian mode, Rate my excuse and Girl Math Wrapped](docs/demo.gif)

## The app

Type what you bought in plain words. The model spots the excuses, a parser pulls out
the numbers, and a receipt printer stamps the verdict.

- **Do the math:** receipts with rotating jokes, a delulu meter and a "boring math" reality check
- **Rate my excuse:** the Excuse Court scores how convincing your girl math is, out of 100, with tips
- **English and Albanian (EN / SQ):** every label, joke and badge is translated. Albanian sentences
  are read with keyword rules, because the classifier was trained on English
- **Girl math bank and 9 badges** that unlock as you use different excuses
- **Girl Math Wrapped:** a story-style recap with your top excuse, most delulu purchase and girl math personality
- **Receipt wall** of your recent receipts, tap one to reprint it
- **Save as image** (drawn on a canvas, no libraries) and **copy for the group chat**
- Sound effects, confetti, works on phones, and everything runs in the browser

## What's inside

```mermaid
flowchart LR
  A[generate.py<br/>synthetic purchases<br/>+ dirty rows] --> B[(data/raw<br/>purchases.jsonl)]
  B --> C[pipeline.py<br/>dedupe, parse, validate,<br/>apply rules engine]
  C --> D[(SQLite warehouse<br/>tables + SQL views)]
  D --> E[training.csv]
  D --> F[insights.json]
  E --> G[train.py<br/>TF-IDF + logistic regression]
  G --> H[model.json + metrics.json]
  F --> W[web app<br/>receipt printer, EN + SQ]
  H --> W
```

| Part | File | What it shows |
|---|---|---|
| Rules engine | `src/girlmath/rules.py` | Business logic as tested, pure functions |
| Data generation | `src/girlmath/generate.py` | Synthetic labeled data with realistic noise |
| ETL pipeline | `src/girlmath/pipeline.py` | Deduplication, parsing, validation with reject reasons, data-quality check, SQL views |
| Classifier | `src/girlmath/train.py` | Multi-label text classification, honest evaluation, model export |
| Extractor | `src/girlmath/extract.py` | Rule-based information extraction (prices, refunds, split counts) |
| Web app | `web/` | Receipt-printer app that runs the model in the browser (no server): bilingual EN/SQ, excuse rating, Wrapped, image export |
| Notebook | `notebooks/girl_math_analysis.ipynb` | EDA, results and error analysis |
| Tests | `tests/` | Unit tests, Python/JavaScript parity tests and Albanian parser tests (11 tests, run on every push) |

## The rules

| Rule | Girl math logic |
|---|---|
| Under €5 | Anything under €5 is free |
| Sale savings | Money saved on a sale is money earned |
| Cash | Cash isn't real money |
| Gift card / store credit | Already spent, so free |
| Prepaid | Paid months ago, so free today |
| Return income | A refund is income |
| Split | You only pay your share |
| Cost per use | Under €1 per use is basically free |

## Pipeline

The raw export is deliberately messy: duplicate rows, missing and negative prices,
comma decimals (`12,50`), inconsistent payment spelling (`GIFT-CARD`, `giftcard`) and two
timestamp formats. The pipeline:

1. drops duplicate `purchase_id`s (180 rows)
2. parses prices and timestamps and normalises payment methods
3. rejects invalid rows **with a reason** into `rejected_rows` (195 rows)
4. recomputes the rules and fails the run if they disagree with the source labels
5. loads `purchases`, `purchase_rules`, `rejected_rows` and `pipeline_runs`, plus views
   `v_monthly`, `v_category`, `v_rules`, `v_payment`

6,180 raw rows, 5,805 loaded.

## Model

TF-IDF on word 1-2 grams, then one logistic regression per rule (one-vs-rest, so a
sentence can trigger several rules). `under_five` is not learned: a bag-of-words model
can't compare numbers, so the extractor reads the price and the rules engine decides.

| Rule | F1, synthetic test (n=1,161) | F1, handwritten test (n=42) |
|---|---|---|
| Sale savings | 1.00 | 0.71 |
| Cash | 1.00 | 0.83 |
| Gift card | 1.00 | 1.00 |
| Store credit | 1.00 | 1.00 |
| Prepaid | 0.99 | 1.00 |
| Return income | 1.00 | 0.83 |
| Split | 1.00 | 0.92 |
| Cost per use | 1.00 | 1.00 |
| **Micro F1** | **0.9997** | **0.889** |
| **Exact match** | **0.999** | **0.786** |

**The important result is the gap.** Near-perfect scores on synthetic data come from the
model learning the generator's templates. The 42 handwritten sentences use different
wording ("got them in the black friday sale", "paid with coins"), and accuracy drops.
That is the classic synthetic-data trap, and the next step is more varied, real text.
See the error analysis in the notebook.

Extractor accuracy (exact match vs the warehouse's true values, 1,500 rows): price 99.1%,
original price 99.4%, refund 99.1%, split 100%, uses 97.5%.

## Run it

Works the same on Windows, macOS and Linux (Python 3.10+):

```
pip install -r requirements.txt
pip install -e .
python -m girlmath all      # generate data, run the pipeline, train the model
python -m pytest            # 11 tests
python -m girlmath serve    # open http://localhost:8000
```

Run these from the project folder.

Open the app through the local server, not by double-clicking `index.html`: browsers
block loading the model file from disk. The parity and Albanian tests need Node.js;
they skip without it.

## Project structure

```
girl-math-basically-free/
├── src/girlmath/          Python package
│   ├── rules.py           girl math rules engine
│   ├── generate.py        synthetic data generator
│   ├── pipeline.py        ETL: raw JSONL -> SQLite warehouse -> exports
│   ├── extract.py         number extractor (prices, refunds, split, uses)
│   ├── train.py           classifier training, evaluation, browser export
│   └── __main__.py        command line: all, generate, pipeline, train, serve
├── web/                   the app (static, deployed to GitHub Pages)
│   ├── index.html
│   ├── girlmath.js        rules, extractors and model inference in JavaScript
│   └── data/              model.json, insights.json, metrics.json
├── notebooks/             analysis and model walkthrough
├── tests/                 pytest suite (Python, JavaScript parity, Albanian)
├── data/handwritten_test.csv   hand-written test sentences
├── reports/metrics.json   latest evaluation results
├── docs/                  demo GIF and screenshot for this README
├── .github/workflows/     CI tests and GitHub Pages deploy
├── pyproject.toml         package setup (pip install -e .)
└── requirements.txt
```

Generated files (`data/raw`, `data/processed`, `data/girlmath.db`, `models/`) are not
committed. `python -m girlmath all` rebuilds them in a few seconds.

## Deploy

The app is fully static: the model runs in JavaScript, so there is no server.
`.github/workflows/pages.yml` publishes the `web/` folder to GitHub Pages on every push
to `main`, and `.github/workflows/ci.yml` rebuilds the data and model and runs the tests.

## Limitations and next steps

- Synthetic data: the classifier overfits to templates. Collect real phrasings (a short
  survey works) and grow the handwritten test set.
- Compare against a small transformer such as DistilBERT.
- Move the warehouse to Postgres and run the pipeline on a schedule.
- The extractor is regex-based; an LLM or a token-classification model could replace it.
- Albanian uses keyword rules. Training a model on Albanian sentences would be the next step.

## Tech

Python, pandas, scikit-learn, SQLite, SQL views, pytest, GitHub Actions, vanilla JavaScript, Canvas API, Web Audio API.

## License

MIT, see [LICENSE](LICENSE). Built by [Blina Sopjani](https://linkedin.com/in/blina-sopjani).
