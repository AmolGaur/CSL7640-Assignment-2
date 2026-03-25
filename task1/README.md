# Word2Vec on IIT Jodhpur Corpus
### NLP Assignment — Learning Word Embeddings from IIT Jodhpur Data

---

## Table of Contents
1. [Project Overview](#project-overview)
2. [Project Structure](#project-structure)
3. [Environment Setup](#environment-setup)
4. [Data Collection Guide](#data-collection-guide)
5. [Running the Pipeline](#running-the-pipeline)
6. [Task Details](#task-details)
   - [Task 1 — Dataset Preparation](#task-1--dataset-preparation)
   - [Task 2 — Model Training](#task-2--model-training)
   - [Task 3 — Semantic Analysis](#task-3--semantic-analysis)
   - [Task 4 — Visualization](#task-4--visualization)
7. [Output Files](#output-files)
8. [Results Summary](#results-summary)
9. [Known Issues & Fixes](#known-issues--fixes)
10. [Dependencies](#dependencies)

---

## Project Overview

This project trains **Word2Vec** models (CBOW and Skip-gram with Negative Sampling) on text collected from IIT Jodhpur's official sources. The goal is to learn word embeddings that capture semantic relationships within the academic domain and analyze the resulting vector space.

**Sources used:**
| File | Source |
|---|---|
| `academic_regulations.txt` | IIT Jodhpur Academic Regulations PDF |
| `courses.txt` | Course syllabi pages |
| `departments.txt` | Department overview pages |
| `faculty.txt` | Faculty profile pages |
| `research.txt` | Research & labs pages |

**Corpus statistics (after preprocessing):**
| Metric | Value |
|---|---|
| Total documents | 5 |
| Total tokens | 25,005 |
| Vocabulary size | 4,576 |
| Top words | lectures, course, tech, student, engineering, ... |

---

## Project Structure

```
word2vec_iitj/
│
├── data/
│   └── raw_texts/                  ← Place your scraped .txt files here
│       ├── academic_regulations.txt
│       ├── courses.txt
│       ├── departments.txt
│       ├── faculty.txt
│       └── research.txt
│
├── models/                         ← Auto-created, stores trained models
│   ├── CBOW_base.model
│   ├── CBOW_large_dim.model
│   ├── CBOW_large_win.model
│   ├── CBOW_more_neg.model
│   ├── SG_base.model
│   ├── SG_large_dim.model
│   ├── SG_large_win.model
│   ├── SG_more_neg.model
│   └── model_registry.pkl
│
├── visualizations/                 ← Auto-created, stores all plots
│   ├── wordcloud.png
│   ├── pca_comparison.png
│   └── tsne_comparison.png
│
├── task1_prepare_data.py           ← Preprocessing & corpus creation
├── task2_train_models.py           ← CBOW & Skip-gram training
├── task3_semantic_analysis.py      ← Nearest neighbours & analogies
├── task4_visualization.py          ← PCA & t-SNE plots
├── run_all.py                      ← Master runner (runs all 4 tasks)
│
├── corpus.txt                      ← Auto-generated cleaned corpus
├── training_results.csv            ← Auto-generated hyperparameter table
├── nearest_neighbors.csv           ← Auto-generated similarity results
├── analogy_results.csv             ← Auto-generated analogy results
│
├── requirements.txt
└── README.md
```

---

## Environment Setup

### Step 1 — Create and activate a conda environment

```bash
conda create -n word2vec_iitj python=3.10 -y
conda activate word2vec_iitj
```

### Step 2 — Install dependencies

```bash
pip install -r requirements.txt
```

> **Important:** If you get an `ImportError: cannot import name 'triu' from 'scipy.linalg'` error, run:
> ```bash
> pip install "scipy==1.11.4" --force-reinstall
> ```
> This is caused by gensim 4.3.2 being incompatible with scipy >= 1.13. See [Known Issues](#known-issues--fixes).

---

## Data Collection Guide

This is the **only manual step** in the pipeline. You need to place at least 3 `.txt` files inside `data/raw_texts/`.

### How to collect text:

1. Open the source webpage or PDF in your browser
2. Select all text (`Cmd+A` / `Ctrl+A`) → Copy (`Cmd+C` / `Ctrl+C`)
3. Paste into a plain `.txt` file and save it in `data/raw_texts/`

### Recommended sources:

| File to create | URL / Source |
|---|---|
| `academic_regulations.txt` | https://iitj.ac.in → Academics → Regulations (download PDF, copy text) |
| `courses.txt` | https://iitj.ac.in → Academics → Courses / Syllabi |
| `departments.txt` | Department pages: CSE, EE, ME, CE, etc. |
| `faculty.txt` | Faculty listing pages — copy bio/research interest text |
| `research.txt` | https://iitj.ac.in/research or individual lab pages |

**Tips:**
- Aim for at least **500 KB** of raw text total for meaningful embeddings
- Remove any non-English characters manually if copy-paste brings Hindi/Devanagari text
- The preprocessing pipeline handles everything else automatically

---

## Running the Pipeline

### Option A — Run everything at once (recommended)

```bash
conda activate word2vec_iitj
python run_all.py
```

### Option B — Run tasks individually

```bash
python task1_prepare_data.py       # Step 1: clean data, build corpus, word cloud
python task2_train_models.py       # Step 2: train 8 models (4 CBOW + 4 SG)
python task3_semantic_analysis.py  # Step 3: nearest neighbours + analogy tests
python task4_visualization.py      # Step 4: PCA and t-SNE plots
```

> Tasks must be run **in order** — each task depends on outputs from the previous one.

---

## Task Details

### Task 1 — Dataset Preparation

**Script:** `task1_prepare_data.py`

**What it does:**
1. Loads all `.txt` files from `data/raw_texts/`
2. Removes non-English (non-ASCII) characters — strips Devanagari/other scripts
3. Lowercases all text
4. Removes URLs, email addresses, standalone digits
5. Removes punctuation and boilerplate formatting artifacts
6. Tokenizes using `nltk.word_tokenize` and `nltk.sent_tokenize`
7. Removes NLTK English stopwords and tokens shorter than 3 characters
8. Saves the clean corpus to `corpus.txt` (one sentence per line, space-separated tokens)
9. Prints dataset statistics
10. Generates and saves a Word Cloud to `visualizations/wordcloud.png`

**Preprocessing pipeline in detail:**
```
Raw text
  → strip non-ASCII (removes Hindi/Devanagari)
  → lowercase
  → remove URLs & emails
  → remove digits
  → remove punctuation
  → sentence split (nltk sent_tokenize)
  → word tokenize (nltk word_tokenize)
  → remove stopwords
  → remove tokens with len ≤ 2
  → save to corpus.txt
```

**Output:**
```
corpus.txt                  — cleaned corpus, one sentence per line
visualizations/wordcloud.png
```

---

### Task 2 — Model Training

**Script:** `task2_train_models.py`

**What it does:**
Trains **8 Word2Vec models** — 4 CBOW variants and 4 Skip-gram variants — using `gensim.models.Word2Vec`. All models use **Negative Sampling** (`hs=0`, `negative>0`).

**Hyperparameter grid:**

| Model Name | Architecture | Embedding Dim | Window Size | Neg Samples | Min Count | Epochs |
|---|---|---|---|---|---|---|
| CBOW_base | CBOW | 100 | 5 | 5 | 2 | 10 |
| CBOW_large_dim | CBOW | **200** | 5 | 5 | 2 | 10 |
| CBOW_large_win | CBOW | 100 | **10** | 5 | 2 | 10 |
| CBOW_more_neg | CBOW | 100 | 5 | **10** | 2 | 10 |
| SG_base | Skip-gram | 100 | 5 | 5 | 2 | 10 |
| SG_large_dim | Skip-gram | **200** | 5 | 5 | 2 | 10 |
| SG_large_win | Skip-gram | 100 | **10** | 5 | 2 | 10 |
| SG_more_neg | Skip-gram | 100 | 5 | **10** | 2 | 10 |

**Key gensim parameters:**
- `sg=0` → CBOW (predicts target word from context)
- `sg=1` → Skip-gram (predicts context words from target)
- `negative=N` → use N negative samples per positive pair
- `hs=0` → disable hierarchical softmax, use negative sampling
- `seed=42` → reproducibility

**Output:**
```
models/CBOW_base.model
models/CBOW_large_dim.model
models/CBOW_large_win.model
models/CBOW_more_neg.model
models/SG_base.model
models/SG_large_dim.model
models/SG_large_win.model
models/SG_more_neg.model
models/model_registry.pkl
training_results.csv
```

---

### Task 3 — Semantic Analysis

**Script:** `task3_semantic_analysis.py`

**What it does:**

**Part 1 — Top-5 Nearest Neighbours (Cosine Similarity)**

For each query word, finds the 5 most similar words in the embedding space using cosine similarity, for both CBOW and Skip-gram base models.

Query words: `research`, `student`, `phd`, `exam`

Example output for `phd`:
```
CBOW:      programs (0.9981), course (0.9981), number (0.9975), programme (0.9975), year (0.9974)
Skip-gram: mtech (0.9933), tech (0.9758), curriculum (0.9729), double (0.9703), linked (0.9688)
```

**Part 2 — Analogy Experiments**

Solves analogies of the form **A : B :: C : ?** using vector arithmetic:

```
answer = vector(B) - vector(A) + vector(C)
```

Analogies tested:
```
UG    : BTech  :: PG      : ?    (degree level mapping)
professor : research :: student : ?    (role-activity mapping)
department : engineering :: school : ?    (structural mapping)
semester  : exam     :: year   : ?    (temporal mapping)
```

**Output:**
```
nearest_neighbors.csv
analogy_results.csv
```

---

### Task 4 — Visualization

**Script:** `task4_visualization.py`

**What it does:**
Projects word embeddings from 100-dimensional space into 2D for visualization. Uses both **PCA** (linear) and **t-SNE** (non-linear), applied to both CBOW and Skip-gram base models. Produces side-by-side comparison plots.

**Word groups visualized:**

| Group | Example Words | Color |
|---|---|---|
| Academic Programs | btech, mtech, phd, msc, degree, program | Red |
| Departments | engineering, computer, electrical, mechanical | Blue |
| Research | research, publication, journal, thesis, lab | Green |
| People | student, faculty, professor, dean, researcher | Orange |
| Admin/Process | exam, semester, course, syllabus, grade | Purple |

**PCA vs t-SNE:**
- **PCA** — Fast, linear, shows global structure. Clusters may overlap for similar domains.
- **t-SNE** — Slow but non-linear, preserves local neighbourhoods. Better for spotting true semantic clusters.

**Output:**
```
visualizations/pca_comparison.png    — side-by-side CBOW vs SG (PCA)
visualizations/tsne_comparison.png   — side-by-side CBOW vs SG (t-SNE)
```

---

## Output Files

| File | Task | Description |
|---|---|---|
| `corpus.txt` | 1 | Cleaned corpus, one tokenized sentence per line |
| `visualizations/wordcloud.png` | 1 | Most frequent words in the corpus |
| `models/CBOW_*.model` | 2 | 4 trained CBOW models |
| `models/SG_*.model` | 2 | 4 trained Skip-gram models |
| `training_results.csv` | 2 | Hyperparameter configurations and vocab sizes |
| `nearest_neighbors.csv` | 3 | Top-5 similar words per query word (both models) |
| `analogy_results.csv` | 3 | Analogy experiment results (both models) |
| `visualizations/pca_comparison.png` | 4 | 2D PCA projections, CBOW vs SG |
| `visualizations/tsne_comparison.png` | 4 | 2D t-SNE projections, CBOW vs SG |

---

## Results Summary

### Dataset Statistics
| Metric | Value |
|---|---|
| Documents | 5 |
| Total Tokens | 25,005 |
| Vocabulary Size | 4,576 |
| Model Vocabulary (min_count=2) | 2,463 |

### Model Training Results
| Model | Vocab | Train Time |
|---|---|---|
| CBOW_base (dim=100, win=5, neg=5) | 2,463 | ~0.12s |
| CBOW_large_dim (dim=200) | 2,463 | ~0.15s |
| SG_base (dim=100, win=5, neg=5) | 2,463 | ~0.34s |
| SG_large_win (win=10) | 2,463 | ~0.58s |

> Skip-gram is ~3× slower than CBOW because it generates one training example per (target, context) pair rather than one per sentence.

### Key Observations

**Nearest Neighbours:**
- CBOW similarities are very high (0.999+) for common words like `research` and `student` — a sign of limited training data where the model collapses to near-identical vectors for many words
- Skip-gram shows more varied, lower similarities (0.85–0.98) which is more realistic for a small corpus
- `exam` was not found in either model's vocabulary — the word appears in the raw text but is likely filtered by `min_count=2`. Fix: lower `min_count=1` in `task2_train_models.py`

**Analogies:**
- `ug`, `btech`, `pg`, `school` are absent from the vocabulary — these abbreviations/words did not survive the `min_count=2` filter or were not present in the source text. Add more text or lower `min_count`.
- `professor:research::student:?` returned `academic` (CBOW) and `proposal` (Skip-gram) — both semantically plausible given IIT context

**Visualization:**
- 33 out of ~55 target words found in vocabulary — reasonable for a ~25K token corpus
- PCA clusters tend to overlap; t-SNE gives cleaner group separation

---

## Known Issues & Fixes

| Error | Cause | Fix |
|---|---|---|
| `ImportError: cannot import name 'triu'` | gensim 4.3.2 + scipy ≥ 1.13 incompatible | `pip install "scipy==1.11.4" --force-reinstall` |
| `DeprecationWarning: Pyarrow` | pyarrow not installed | `pip install pyarrow` |
| `Total sentences: 5` (very low) | Sentence splitter not splitting correctly | Use the updated `task1_prepare_data.py` which uses `nltk.sent_tokenize` |
| `'exam' not in vocabulary` | Word filtered by `min_count=2` | Lower to `min_count=1` in `task2_train_models.py` line 22 |
| `Words not in vocab: ['ug', 'btech']` | Abbreviations absent or filtered from corpus | Add more source text containing these terms |
| t-SNE error on very few words | `perplexity` must be < n_samples | Script auto-clamps perplexity; add more source data |
| CBOW similarities all ~0.999 | Corpus too small — model underfits | Collect more raw text (aim for >200K tokens) |

---

## Dependencies

```
gensim==4.3.2        # Word2Vec implementation
scipy==1.11.4        # Required by gensim (pinned for compatibility)
nltk==3.8.1          # Tokenization and stopwords
matplotlib==3.8.2    # Plotting
scikit-learn==1.4.0  # PCA and t-SNE
wordcloud==1.9.3     # Word cloud generation
numpy==1.26.4        # Numerical operations
pandas==2.2.0        # Results tables and CSV export
seaborn==0.13.2      # Plot styling
pyarrow              # pandas optional dependency
```

Python version: **3.10** (via Miniconda)
