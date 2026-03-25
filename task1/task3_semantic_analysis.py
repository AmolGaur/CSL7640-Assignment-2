"""
TASK 3: SEMANTIC ANALYSIS
For the best CBOW and Skip-gram models:
  1. Find top-5 nearest neighbours for target words (cosine similarity)
  2. Perform analogy experiments
"""

import os
import pickle
import numpy as np
import pandas as pd
from gensim.models import Word2Vec

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
MODELS_DIR = "models"

# Words to analyse (duplicate "exam" in problem statement — kept as given)
TARGET_WORDS = ["research", "student", "phd", "exam"]

# Analogies: (A, B, C) → B - A + C ≈ D
# i.e. A:B :: C:D
ANALOGIES = [
    ("ug",          "btech",       "pg"),        # UG:BTech :: PG:?
    ("professor",   "research",    "student"),   # professor:research :: student:?
    ("department",  "engineering", "school"),    # department:engineering :: school:?
    ("semester",    "exam",        "year"),      # semester:exam :: year:?
]

# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────

def load_best_models():
    """Load base CBOW and Skip-gram models."""
    cbow_path = os.path.join(MODELS_DIR, "CBOW_base.model")
    sg_path   = os.path.join(MODELS_DIR, "SG_base.model")

    if not os.path.exists(cbow_path) or not os.path.exists(sg_path):
        raise FileNotFoundError(
            "Models not found. Run task2_train_models.py first."
        )

    cbow_model = Word2Vec.load(cbow_path)
    sg_model   = Word2Vec.load(sg_path)
    return cbow_model.wv, sg_model.wv


def get_nearest_neighbors(wv, word: str, topn: int = 5):
    """Return top-n most similar words and their cosine similarities."""
    word = word.lower()
    if word not in wv:
        return [(f"['{word}' not in vocabulary]", 0.0)]
    return wv.most_similar(word, topn=topn)


def analogy(wv, word_a: str, word_b: str, word_c: str, topn: int = 5):
    """
    Solve: A is to B as C is to ?
    Uses: vector(B) - vector(A) + vector(C)
    """
    words = [word_a, word_b, word_c]
    in_vocab = [w for w in words if w in wv]
    missing  = [w for w in words if w not in wv]

    if missing:
        return None, f"Words not in vocab: {missing}"

    try:
        results = wv.most_similar(
            positive=[word_b, word_c],
            negative=[word_a],
            topn=topn,
        )
        return results, None
    except Exception as e:
        return None, str(e)


def print_section(title: str):
    print(f"\n{'═'*60}")
    print(f"  {title}")
    print(f"{'═'*60}")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    print("=" * 60)
    print("TASK 3 — SEMANTIC ANALYSIS")
    print("=" * 60)

    cbow_wv, sg_wv = load_best_models()
    print(f"\nCBOW vocab size : {len(cbow_wv):,}")
    print(f"SG vocab size   : {len(sg_wv):,}")

    # ── 1. Nearest Neighbours ──────────────────────────────────
    print_section("1. TOP-5 NEAREST NEIGHBOURS (Cosine Similarity)")

    nn_rows = []
    for word in TARGET_WORDS:
        cbow_nn = get_nearest_neighbors(cbow_wv, word)
        sg_nn   = get_nearest_neighbors(sg_wv,   word)

        print(f"\n  Query word: '{word}'")
        print(f"  {'Rank':<5} {'CBOW Neighbour':<25} {'CBOW Sim':>10}    {'SG Neighbour':<25} {'SG Sim':>10}")
        print(f"  {'─'*4} {'─'*24} {'─'*10}    {'─'*24} {'─'*10}")

        for i, ((cw, cs), (sw, ss)) in enumerate(zip(cbow_nn, sg_nn), 1):
            print(f"  {i:<5} {cw:<25} {cs:>10.4f}    {sw:<25} {ss:>10.4f}")
            nn_rows.append({
                "Query Word"    : word,
                "Rank"          : i,
                "CBOW Neighbour": cw,
                "CBOW Similarity": round(cs, 4),
                "SG Neighbour"  : sw,
                "SG Similarity" : round(ss, 4),
            })

    pd.DataFrame(nn_rows).to_csv("nearest_neighbors.csv", index=False)
    print("\n→ Saved: nearest_neighbors.csv")

    # ── 2. Analogy Experiments ─────────────────────────────────
    print_section("2. ANALOGY EXPERIMENTS  (A:B :: C:?)")

    analogy_rows = []
    for word_a, word_b, word_c in ANALOGIES:
        print(f"\n  {word_a.upper()} : {word_b.upper()} :: {word_c.upper()} : ?")

        for model_name, wv in [("CBOW", cbow_wv), ("Skip-gram", sg_wv)]:
            results, err = analogy(wv, word_a, word_b, word_c)
            if err:
                print(f"    [{model_name}] {err}")
                continue
            top_word, top_sim = results[0]
            print(f"    [{model_name}] Top answer: '{top_word}' (sim={top_sim:.4f})")
            print(f"             Full top-5: {[(w, round(s,4)) for w,s in results]}")

            for rank, (w, s) in enumerate(results, 1):
                analogy_rows.append({
                    "Analogy"  : f"{word_a}:{word_b}::{word_c}:?",
                    "Model"    : model_name,
                    "Rank"     : rank,
                    "Answer"   : w,
                    "Similarity": round(s, 4),
                })

    pd.DataFrame(analogy_rows).to_csv("analogy_results.csv", index=False)
    print("\n→ Saved: analogy_results.csv")

    # ── 3. Discussion ──────────────────────────────────────────
    print_section("3. DISCUSSION")
    print("""
  Semantic Meaningfulness:
  ─────────────────────────────────────────────────────────
  • Words like 'research', 'phd', 'student' are expected to be
    highly frequent in IIT Jodhpur data and thus should have
    well-formed embedding neighbourhoods.

  • Skip-gram typically finds better embeddings for rare words
    because it optimises per (target, context) pair.

  • CBOW averages context and is faster but may blur rare words.

  • Analogy quality depends on corpus size; a small corpus (<1M
    tokens) may yield noisy analogy results. The UG:BTech::PG:?
    analogy is a good litmus test for domain capture.
  ─────────────────────────────────────────────────────────
    """)


if __name__ == "__main__":
    main()