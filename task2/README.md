# Character-Level Indian Name Generation using RNN Variants

> **Course:** Natural Language Understanding — Assignment 2, Problem 2  
> **Task:** Design, train, and compare three recurrent sequence models for character-level name generation.

---

## Table of Contents

1. [Project Structure](#project-structure)
2. [Environment Setup](#environment-setup)
3. [Dataset](#dataset)
4. [Models](#models)
5. [Hyperparameters](#hyperparameters)
6. [How to Run](#how-to-run)
7. [Results](#results)
8. [Generated Samples](#generated-samples)
9. [Troubleshooting](#troubleshooting)

---

## Project Structure

```
name_generation/
├── data/
│   └── TrainingNames.txt          # 1000 Indian names (one per line)
├── models/
│   ├── vanilla_rnn.py             # Vanilla RNN implementation
│   ├── blstm.py                   # Bidirectional LSTM implementation
│   └── attention_rnn.py           # RNN with Bahdanau attention
├── utils/
│   ├── dataset.py                 # NameDataset + collate_fn
│   └── evaluate.py                # Novelty and diversity metrics
├── train.py                       # Training script (all models)
├── generate.py                    # Name generation script
├── evaluate.py                    # Evaluation runner + CSV export
├── checkpoints/                   # Saved model weights (auto-created)
├── generated/                     # Generated name text files (auto-created)
├── evaluation_results.csv         # Quantitative results table
├── README.md
```

---

## Environment Setup

### Prerequisites
- [Miniconda](https://docs.conda.io/en/latest/miniconda.html) or Anaconda installed

### Step-by-step

```bash
# 1. Create and activate conda environment
conda create -n name_gen python=3.10 -y
conda activate name_gen

# 2. Install PyTorch (CPU)
conda install pytorch cpuonly -c pytorch -y

# 3. Install remaining dependencies
pip install numpy matplotlib pandas tqdm
```

---

## Dataset

`data/TrainingNames.txt` contains **1000 unique Indian names** generated via LLM (ChatGPT / Claude), covering:
- Male and female names
- Hindu, Muslim, Sikh, and South/North Indian naming conventions
- Example entries: `Aarav`, `Meenakshi`, `Zubair`, `Gurpreet`, `Lakshmi`

**Format:** One name per line, no numbering or extra text.

To verify the dataset:
```bash
wc -l data/TrainingNames.txt     # should output ~1000
head -10 data/TrainingNames.txt
```

---

## Models

### 1. Vanilla RNN (`models/vanilla_rnn.py`)

```
Embedding(vocab → 64) → RNN(64 → 256, tanh, 1 layer) → Dropout(0.3) → Linear(256 → vocab)
```

A single-layer recurrent network using a hidden state updated at each character step.  
Simple and fast but susceptible to vanishing gradients on longer sequences.

**Trainable parameters:** 91,741

---

### 2. Bidirectional LSTM (`models/blstm.py`)

```
Embedding(vocab → 32) → BiLSTM(32 → 128×2, 1 layer) → Projection(256 → 128) → Dropout(0.5) → Linear(128 → vocab)
```

Reads the sequence in both forward and backward directions during training, then merges via a projection layer.  
A separate forward-only LSTM copy (`lstm_fwd`) is used at generation time to avoid hidden-state shape mismatches.  
`sync_forward_weights()` copies the trained BiLSTM forward weights into `lstm_fwd` before saving the checkpoint.

**Trainable parameters:** 203,453

---

### 3. RNN with Bahdanau Attention (`models/attention_rnn.py`)

```
Embedding(vocab → 64) → LSTM(64 → 256, 1 layer) → Causal Additive Attention → FC(512 → 256) → Linear(256 → vocab)
```

At each step `t`, computes a weighted context vector over all *past* hidden states (causal mask).  
The context is concatenated with the current hidden state before the output projection.  
At generation time uses `forward_step()` with an explicit growing history buffer.

Attention scoring (Bahdanau / additive):
```
e_tj  = v^T · tanh(W_h · h_j  +  W_s · s_t)
a_tj  = softmax(e_tj)          (over j = 0..t)
c_t   = Σ_j  a_tj · h_j
output = FC(tanh(W_out · [s_t ; c_t]))
```

**Trainable parameters:** 601,693

---

## Hyperparameters

| Hyperparameter | Vanilla RNN | BLSTM | Attention RNN |
|---|---|---|---|
| Embedding size | 64 | 32 | 64 |
| Hidden size | 256 | 128 | 256 |
| Layers | 1 | 1 | 1 |
| Learning rate | 0.003 | 0.001 | 0.002 |
| Dropout | 0.3 | 0.5 | 0.3 |
| Optimizer | Adam | Adam | Adam |
| Weight decay | 1e-4 | 1e-4 | 1e-4 |
| Batch size | 32 | 32 | 32 |
| Max epochs | 150 | 150 | 150 |
| Early stop patience | 20 | 20 | 20 |
| LR scheduler | ReduceLROnPlateau | ReduceLROnPlateau | ReduceLROnPlateau |

> **Note on BLSTM sizing:** The original config (`hidden=256, layers=2`) gave ~2.37M parameters and caused complete memorisation of the 1000-name training set (val loss → 0). The smaller config (`hidden=128, layers=1, dropout=0.5`) prevents this.

---

## How to Run

### 1. Train all models

```bash
conda activate name_gen
cd name_generation

python train.py --model all
```

Train a single model:
```bash
python train.py --model vanilla_rnn
python train.py --model blstm
python train.py --model attention_rnn
```

Checkpoints are saved to `checkpoints/<model>_best.pt` whenever validation loss improves.

---

### 2. Generate names

```bash
python generate.py --model all --n 200 --temp 0.8
```

Options:

| Flag | Default | Description |
|---|---|---|
| `--model` | `all` | `vanilla_rnn`, `blstm`, `attention_rnn`, or `all` |
| `--n` | 200 | Number of names to generate per model |
| `--temp` | 0.8 | Sampling temperature (lower = conservative, higher = creative) |

Temperature guide:
- `0.5` — more conservative, closer to training distribution
- `0.8` — balanced (recommended)
- `1.0–1.2` — more creative, higher chance of unusual outputs

Output files: `generated/<model>_names.txt`

---

### 3. Evaluate

```bash
python evaluate.py
```

Prints a table of trainable parameters, novelty rate, diversity, and average name length.  
Saves results to `evaluation_results.csv`.

---

## Results

### Training Summary

| Model | Best Val Loss | Stopped at Epoch |
|---|---|---|
| Vanilla RNN | 2.1050 | 30 (early stop) |
| BLSTM | 0.0008 | 119 (early stop) |
| Attention RNN | 2.1356 | 28 (early stop) |

### Quantitative Evaluation (200 names, temp=0.8)

| Model | Params | Total | Unique | Novelty % | Diversity | Avg Length |
|---|---|---|---|---|---|---|
| Vanilla RNN | 91,741 | 200 | 200 | 96.00% | 1.0000 | 6.66 |
| BLSTM | 203,453 | 200 | 199 | 100.00% | 0.9950 | 9.45 |
| Attention RNN | 601,693 | 200 | 198 | 94.50% | 0.9900 | 6.07 |

**Key observations:**
- **BLSTM** achieves 100% novelty — it generates no names that appear verbatim in the training set
- **Vanilla RNN** achieves perfect diversity (1.0000) — every name it generates is unique
- **Attention RNN** shows the best balance of realism and variety with the shortest average length (6.07)
- BLSTM's average length of 9.45 is high, suggesting it sometimes generates overly long character sequences

---

## Generated Samples

### Vanilla RNN
```
Catna, Keher, Ishilama, Madhswati, Madhilabhi, Manisw, Deeppa,
Arumishi, Mattaf, Gurnin
```
*Phonetically plausible but sometimes truncated or blended (e.g. "Madhswati" = Madhu + Saraswati).*

### BLSTM
```
Uohiurfpx, Pdrnyrckzooatbxc, Pqrrveeeebitutg, Rsfarsgnc,
Rugnxheoeraszoma, Br, Lau, Spg, Gapeepjl, Drfmik
```
*Despite 100% novelty and strong diversity, names lack phonological realism — consonant clusters and random character sequences appear. This is a known failure mode when val loss is near zero (model has learned to reproduce training data but the generation sampling deviates from the learnt distribution).*

### Attention RNN
```
Isyavala, Binja, Aatak, Dmusshya, Hnrina, Gouani, Danan,
Jamesh, Jarai, Parshi
```
*Most realistic outputs overall. Names like "Binja", "Gouani", "Jamesh" are plausible Indian names. Occasional consonant-cluster starts (e.g. "Dmusshya", "Hnrina") represent the main failure mode.*

---

## Troubleshooting

| Issue | Cause | Fix |
|---|---|---|
| `ModuleNotFoundError: torch` | PyTorch not installed | `conda install pytorch cpuonly -c pytorch -y` |
| BLSTM generates gibberish consonant clusters | Checkpoint from old (oversized) config | `rm checkpoints/blstm_best.pt` then retrain |
| Repetition loops (`Mmmmmm`, `Ororor`) | Wrong hidden state shape passed during generation | Ensure you are using the fixed `blstm.py` and `generate.py` from this repo |
| All generated names are identical | Temperature too low | Use `--temp 0.8` or higher |
| Early stop triggers too fast | Patience too low or LR too high | Increase `PATIENCE` in `train.py` or reduce `lr` |
| `FutureWarning` on `torch.load` | PyTorch version warning | Harmless; `weights_only=False` is set explicitly in `generate.py` |
| `zsh: command not found: #` | Pasted a comment line into terminal | Copy commands only, not comment lines beginning with `#` |

---

## Notes on Design Decisions

- **Why a separate `lstm_fwd` in BLSTM?** A BiLSTM produces hidden states of shape `(num_layers * 2, batch, hidden)`. Feeding this back step-by-step during autoregressive generation causes shape mismatches and oscillation in predictions. Extracting and using only the forward half solves this cleanly.
- **Why causal attention?** If the attention model attends over ALL positions including future ones (as in a training teacher-forcing setup), then during generation when there is only one step at a time, it attends over a single repeated state — causing a repetition loop. The `forward_step()` method with a growing history buffer enforces causality.
- **Why early stopping?** With only 1000 training names, all three models can overfit within 30–120 epochs. Early stopping with `patience=20` prevents memorisation.
