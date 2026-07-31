# Fake News Detector

A fake-news classifier built from scratch as a hands-on learning project —
full pipeline from raw data to a live, interactive dashboard, plus a
head-to-head comparison against transformer embeddings.

## Results

| Model | Accuracy | Notes |
|---|---|---|
| TF-IDF + Logistic Regression | 93% | First working baseline |
| **TF-IDF + stylistic features + SVM** | **95%** | **Production model** |
| Transformer embeddings (MiniLM) + Logistic Regression | 87% | Stretch-goal comparison |
| Transformer embeddings + stylistic features | 87.5% | Confirmed the gap wasn't feature-related |

The classical TF-IDF approach beat transformer sentence embeddings on this
task by a meaningful margin — see [Why TF-IDF beat transformers](#why-tf-idf-beat-transformers-here)
below for why, and why that's not a contradiction.

## The story

This started as a straightforward "train a classifier on a Kaggle dataset"
project and turned into a real debugging exercise:

**1. Reuters dateline leakage.** The first trained model hit ~95% test
accuracy almost immediately — too easily. Turned out the "real" articles in
the training data nearly all started with `"WASHINGTON (Reuters) -"`, so the
model was learning to detect wire-service formatting, not misinformation.
Fixed by stripping datelines, image-caption boilerplate, and other
source-format artifacts before training (`text_clean.py`).

**2. Domain mismatch.** Even after fixing the leakage, live headlines from
NewsAPI were getting flagged fake at a much higher rate than made sense —
23 of 24 test headlines on one run. Diagnosis (`diagnose_model.py`) showed
training data was almost entirely US political wire reporting, so anything
outside that domain (wildlife, sports, science) had no "real" signal to
match against. Fixed by merging in
[WELFake](https://www.kaggle.com/datasets/saurabhshahane/fake-news-classification),
a more topically diverse dataset — though this surfaced a second bug first:

**3. Label convention mismatch.** WELFake uses the *opposite* label
convention from the original dataset (`1 = fake` instead of `0 = fake`).
Merging it in directly without noticing collapsed training accuracy to
~50% — random-chance territory, since half the data was mislabeled relative
to the other half. Caught by inspecting sample headlines per label value
before trusting the merge.

**4. Model + feature comparison.** Cross-validated Logistic Regression, SGD,
and linear SVM, and added hand-engineered stylistic features (capitalization
ratio, exclamation marks, word count) alongside TF-IDF to catch
clickbait-style signals that word frequency alone misses. SVM won cleanly
(94.75% CV, confirmed at 95% on held-out test).

**5. Transformer stretch goal.** Swapped TF-IDF for sentence embeddings from
a pretrained transformer (`all-MiniLM-L6-v2`) to see if semantic
understanding would beat word-frequency counting. It didn't — see below.

### Why TF-IDF beat transformers here

This dataset's most predictive signal turned out to be *lexical*: specific
words like `reuters`, `washington`, and particular political vocabulary
after the dateline fix, rather than deep semantic content. TF-IDF represents
each of those as its own explicit feature, so a linear classifier can assign
a precise weight to a literal word. A 384-dimensional transformer embedding
compresses an entire sentence into a fixed-size vector optimized for
*semantic similarity* — good at knowing two differently-worded sentences
mean the same thing, but that compression discards exactly the
specific-word signal that happened to be most predictive here. Adding the
same stylistic features to the transformer pipeline barely moved the
needle (87.0% → 87.5%), confirming the gap was structural, not a missing
ingredient.

This isn't a general "transformers lose to TF-IDF" finding — for a task
like topic classification or semantic search, embeddings would likely win.
It's specific to a task where the actual signal is closer to "surface
pattern detection" than "meaning."

## Stack

- **SQLite** — stores articles (labeled + unlabeled) and predictions
- **pandas** — cleans and reshapes data
- **scikit-learn** — TF-IDF + Logistic Regression classifier
- **News API** — pulls live articles to classify

## Project structure

```
fake_news_detector/
├── db/
│   ├── schema.sql              # table definitions
│   └── db_utils.py             # connection + query helpers
├── data/
│   └── load_dataset.py         # loads a labeled CSV dataset into SQLite
├── models/                     # trained model + metrics land here
├── templates/
│   ├── index.html              # dashboard page template
│   └── _feed.html              # feed partial (shared by page + AJAX)
├── static/
│   ├── style.css                # dashboard styling
│   └── dashboard.js             # live filtering, charts, animations
├── app.py                       # Flask dashboard
├── fetch_news.py                # pulls live articles from News API
├── train.py                     # trains TF-IDF + stylistic-features model
├── train_transformer.py         # stretch goal: sentence-embedding model
├── predict.py                   # classifies with the TF-IDF model
├── predict_transformer.py       # classifies with the transformer model
├── diagnose_model.py            # inspects model bias, word weights, length mismatch
├── text_clean.py                # strips dataset artifacts (Reuters datelines etc.)
├── style_features.py            # caps ratio, exclamation marks, etc.
├── model_utils.py               # feature/coefficient introspection for explain + diagnose
├── run_pipeline.py              # orchestrates fetch + predict, with logging
├── run_pipeline.bat             # Windows Task Scheduler entry point
├── .env.example                 # copy to .env and add your News API key
├── .gitignore
└── requirements.txt
```

## Setup

```bash
cd fake_news_detector
pip install -r requirements.txt
```

## 1. Get labeled training data

News API only gives you *current, unlabeled* articles — you need a labeled
dataset to train on. A common choice is Kaggle's "Fake and Real News
Dataset" (ships as `Fake.csv` + `True.csv`).

```bash
python data/load_dataset.py --fake-csv path/to/Fake.csv --real-csv path/to/True.csv
```

Or, if you have a single CSV with an explicit label column (0 = fake, 1 = real):

```bash
python data/load_dataset.py --csv path/to/news.csv --label-col label
```

This creates `db/fake_news.db` and populates the `articles` table.

## 2. Train the model

```bash
python train.py
```

This trains a TF-IDF + stylistic-features pipeline with Logistic Regression
by default, prints precision / recall / F1 and a confusion matrix, and saves
the fitted model to `models/model.joblib`.

The stylistic features (capitalization ratio, exclamation/question mark
counts, average word length, all-caps word ratio, word count) capture
clickbait-style signals that word-frequency alone can miss — e.g. a headline
in "SHOCKING!!!" style versus level, factual phrasing.

**Try a different classifier:**
```bash
python train.py --model svm      # LinearSVC (calibrated for confidence scores)
python train.py --model sgd      # SGDClassifier (fast, good on large datasets)
python train.py --model logreg   # Logistic Regression (default)
```

**Compare all three with cross-validation before committing to one:**
```bash
python train.py --compare-models --cv-folds 5
```
This reports mean F1 across folds for each classifier without saving
anything — use it to decide which `--model` to actually train and save.

## 3. Pull live articles

```bash
export NEWS_API_KEY=your_key_here
python fetch_news.py --query "climate change" --page-size 50
# or
python fetch_news.py --top-headlines --country us
```

Live articles are stored in `articles` with `label = NULL`.

## 4. Classify

```bash
# Classify every unlabeled article currently in the DB
python predict.py

# Or classify an ad-hoc string
python predict.py --text "Scientists confirm the moon is made of cheese"
```

Predictions (label, confidence, model version) are saved to the
`predictions` table, joined to `articles` via `article_id`.

## 5. Browse results in the dashboard

A local web dashboard ("The Verification Desk") lets you browse classified
articles, filter by fake/real, search, and test one-off headlines in the
browser instead of the terminal.

```bash
python app.py
```

Then open **http://127.0.0.1:5000** in your browser. It reads live from
`db/fake_news.db`, so anything you fetch/classify via `fetch_news.py` +
`predict.py` shows up automatically on refresh — no separate step needed.

The dashboard is fully interactive:
- **Live filtering & search** — typing in the search box or clicking
  Fake/Real/All updates the feed instantly via AJAX, no page reload
- **Charts** — a fake/real split donut chart and a classifications-over-time
  trend chart, both driven by live data from the database
- **"Why flagged?"** — click the `why?` button on any article to see the
  specific words that pushed the model toward its verdict (red = pushed
  toward fake, green = pushed toward real), computed on the fly from the
  model's actual TF-IDF weights
- **AJAX headline testing** — the "test a headline" box classifies instantly
  without reloading the page

## 6. Automate it (scheduled fetch + classify)

Instead of running `fetch_news.py` and `predict.py` by hand, set them up to
run automatically on a schedule.

### Step 1: Store your API key permanently

Copy `.env.example` to `.env` in the project root, then edit it:

```
NEWS_API_KEY=your_actual_key_here
```

`fetch_news.py` loads this automatically now, so you no longer need to run
`$env:NEWS_API_KEY = "..."` every time you open a new terminal. `.env` is
already excluded via `.gitignore` so your key won't end up on GitHub if you
push this project.

### Step 2: Test the pipeline manually

```powershell
python run_pipeline.py
```

This runs `fetch_news.py` (top headlines, US, by default) followed by
`predict.py`, and logs everything — including failures — to
`logs\pipeline.log` with timestamps. Check that file to confirm a run
actually worked, especially useful once it's running unattended.

You can also customize what gets fetched each run:
```powershell
python run_pipeline.py --query "climate change" --page-size 50
python run_pipeline.py --top-headlines --country gb
```

### Step 3: Schedule it with Windows Task Scheduler

1. Open **Task Scheduler** (search for it in the Start menu)
2. Click **Create Basic Task** (right panel)
3. Name it something like "Fake News Detector Pipeline", click **Next**
4. Choose a trigger — **Daily** or **Hourly** (pick "Daily" then edit
   recurrence afterward if you want more frequent runs), click **Next**
5. Set a start time, click **Next**
6. Action: **Start a program**, click **Next**
7. **Program/script**: browse to and select `run_pipeline.bat` inside your
   project folder (e.g. `C:\fake news detector\Fake-News-Detector\run_pipeline.bat`)
8. Leave "Add arguments" and "Start in" blank — the `.bat` file sets its own
   working directory automatically
9. Click **Next**, then **Finish**

To test it immediately rather than waiting for the schedule: find the task
in the Task Scheduler Library list, right-click it, and choose **Run**.
Then check `logs\pipeline.log` to confirm it worked.

### Notes

- News API's free tier has a daily request limit — don't schedule this to
  run more often than a few times a day, or you may hit it.
- `run_pipeline.py` skips `predict.py` if `fetch_news.py` fails (e.g. bad
  API key, no internet, rate limit), so you won't get confusing partial runs.
- The dashboard (`app.py`) reads live from the database, so once this is
  scheduled, refreshing the dashboard in your browser is enough to see new
  results — no need to keep a terminal open.

## Notes & next steps

- **Class balance**: `LogisticRegression(class_weight="balanced")` is used
  since fake/real datasets are often imbalanced.
- **Evaluation**: don't rely on accuracy alone — check the confusion matrix
  in the `train.py` output, since false positives (real flagged as fake)
  and false negatives have different real-world costs.
- **Improving the model**: try `PassiveAggressiveClassifier` or
  `LinearSVC` as drop-in replacements in `train.py`'s `build_pipeline()`,
  or add features beyond TF-IDF (e.g. source credibility, article length,
  punctuation/caps ratio for clickbait detection).
- **Retraining**: re-run `train.py` any time you load more labeled data;
  it always retrains from scratch on everything in the `articles` table
  with a non-null `label`.

## Stretch goal: transformer embeddings

TF-IDF only sees which words appear, not what they mean — "the bill passed
easily" and "the bill was rejected" look almost identical to a bag-of-words
model. `train_transformer.py` swaps in sentence embeddings from a small
pretrained transformer (`all-MiniLM-L6-v2`) instead: each article becomes a
384-number vector that captures meaning and context, and a classifier trains
on those vectors instead of word counts. No GPU or fine-tuning needed — it's
a frozen pretrained model doing inference, not training itself.

```bash
pip install sentence-transformers
python train_transformer.py
```

The first run downloads the embedding model (~80MB) from Hugging Face, so
you'll need internet access once; after that it's cached locally and works
offline. If you already have a TF-IDF model trained (`models/model.joblib`),
`train_transformer.py` automatically prints a side-by-side accuracy
comparison against it, so you can see directly whether the transformer
approach earns its extra weight and complexity on your data.

Speed things up while experimenting:
```bash
python train_transformer.py --sample-size 20000
```

Classify with the transformer model (separate from `predict.py`, which
still uses the TF-IDF model):
```bash
python predict_transformer.py
python predict_transformer.py --text "some headline to test"
```

This is intentionally a standalone comparison tool rather than wired into
`app.py`/the dashboard — word-level "why flagged?" explanations don't
translate cleanly to dense embedding vectors the way they do for TF-IDF, so
integrating it fully would need a different kind of explanation (e.g.
highlighting which training examples are nearest in embedding space) as a
further step.
