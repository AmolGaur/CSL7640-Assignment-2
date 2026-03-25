"""
TASK 2: MODEL TRAINING
Trains CBOW and Skip-gram Word2Vec models with multiple hyperparameter
configurations and saves results in a formatted table.
"""

import os
import time
import pickle
import pandas as pd
from gensim.models import Word2Vec

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
MODELS_DIR  = "models"
CORPUS_FILE = "corpus.txt"

# Hyperparameter grid
# sg=0 → CBOW,  sg=1 → Skip-gram
CONFIGS = [
    # (model_name,  sg, vector_size, window, negative, min_count, epochs)
    ("CBOW_base",       0, 100, 5,  5, 2, 10),
    ("CBOW_large_dim",  0, 200, 5,  5, 2, 10),
    ("CBOW_large_win",  0, 100, 10, 5, 2, 10),
    ("CBOW_more_neg",   0, 100, 5, 10, 2, 10),
    ("SG_base",         1, 100, 5,  5, 2, 10),
    ("SG_large_dim",    1, 200, 5,  5, 2, 10),
    ("SG_large_win",    1, 100, 10, 5, 2, 10),
    ("SG_more_neg",     1, 100, 5, 10, 2, 10),
]

# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────

def load_corpus(corpus_file: str) -> list[list[str]]:
    """Load tokenized corpus — one sentence per line."""
    sentences = []
    with open(corpus_file, "r", encoding="utf-8") as f:
        for line in f:
            tokens = line.strip().split()
            if tokens:
                sentences.append(tokens)
    return sentences


def train_model(sentences, sg, vector_size, window, negative, min_count, epochs):
    """Train and return a gensim Word2Vec model."""
    model = Word2Vec(
        sentences=sentences,
        vector_size=vector_size,
        window=window,
        min_count=min_count,
        sg=sg,                  # 0=CBOW, 1=Skip-gram
        negative=negative,      # negative sampling
        hs=0,                   # use negative sampling (not hierarchical softmax)
        workers=4,
        epochs=epochs,
        seed=42,
    )
    return model


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    os.makedirs(MODELS_DIR, exist_ok=True)

    print("=" * 60)
    print("TASK 2 — MODEL TRAINING")
    print("=" * 60)

    if not os.path.exists(CORPUS_FILE):
        raise FileNotFoundError(
            f"'{CORPUS_FILE}' not found. Run task1_prepare_data.py first."
        )

    sentences = load_corpus(CORPUS_FILE)
    print(f"\nCorpus loaded: {len(sentences):,} sentences\n")

    results = []
    trained_models = {}

    for cfg in CONFIGS:
        name, sg, vec_size, window, negative, min_count, epochs = cfg
        arch = "CBOW" if sg == 0 else "Skip-gram"
        print(f"Training {name} ({arch}, dim={vec_size}, win={window}, neg={negative}) ...", end=" ", flush=True)

        t0 = time.time()
        model = train_model(sentences, sg, vec_size, window, negative, min_count, epochs)
        elapsed = time.time() - t0

        vocab_size = len(model.wv)
        model_path = os.path.join(MODELS_DIR, f"{name}.model")
        model.save(model_path)

        print(f"done in {elapsed:.1f}s  |  vocab={vocab_size:,}")

        results.append({
            "Model Name"    : name,
            "Architecture"  : arch,
            "Embedding Dim" : vec_size,
            "Window Size"   : window,
            "Neg Samples"   : negative,
            "Min Count"     : min_count,
            "Epochs"        : epochs,
            "Vocab Size"    : vocab_size,
            "Train Time (s)": round(elapsed, 2),
        })
        trained_models[name] = model

    # Save summary table
    df = pd.DataFrame(results)
    print("\n── Training Summary ─────────────────────────────────")
    print(df.to_string(index=False))
    print("─────────────────────────────────────────────────────")
    df.to_csv("training_results.csv", index=False)
    print("\nResults saved → training_results.csv")

    # Pickle model references for other tasks
    with open(os.path.join(MODELS_DIR, "model_registry.pkl"), "wb") as f:
        pickle.dump({k: v.wv for k, v in trained_models.items()}, f)
    print("Model registry saved → models/model_registry.pkl")

    return trained_models


if __name__ == "__main__":
    main()