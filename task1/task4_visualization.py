"""
TASK 4: VISUALIZATION
Projects word embeddings into 2D using PCA and t-SNE.
Produces side-by-side plots for CBOW vs Skip-gram for both methods.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from gensim.models import Word2Vec
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
MODELS_DIR     = "models"
VIS_DIR        = "visualizations"

# Thematic word groups to visualise
WORD_GROUPS = {
    "Academic Programs" : ["btech", "mtech", "phd", "msc", "diploma", "undergraduate", "postgraduate", "degree", "program"],
    "Departments"       : ["engineering", "computer", "electrical", "mechanical", "chemistry", "physics", "mathematics", "biology"],
    "Research"          : ["research", "publication", "journal", "conference", "thesis", "dissertation", "lab", "experiment"],
    "People"            : ["student", "faculty", "professor", "director", "dean", "staff", "researcher", "scholar"],
    "Admin/Process"     : ["exam", "semester", "course", "syllabus", "grade", "attendance", "registration", "fee"],
}

# Colours per group
GROUP_COLORS = {
    "Academic Programs" : "#e74c3c",
    "Departments"       : "#3498db",
    "Research"          : "#2ecc71",
    "People"            : "#f39c12",
    "Admin/Process"     : "#9b59b6",
}

# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────

def load_models():
    cbow_wv = Word2Vec.load(os.path.join(MODELS_DIR, "CBOW_base.model")).wv
    sg_wv   = Word2Vec.load(os.path.join(MODELS_DIR, "SG_base.model")).wv
    return cbow_wv, sg_wv


def filter_vocab_words(wv, word_groups: dict) -> tuple[list[str], list[str], list[np.ndarray]]:
    """Return (words_in_vocab, group_labels, vectors)."""
    words, labels, vectors = [], [], []
    for group, word_list in word_groups.items():
        for w in word_list:
            w = w.lower()
            if w in wv:
                words.append(w)
                labels.append(group)
                vectors.append(wv[w])
    return words, labels, np.array(vectors)


def project_pca(vectors: np.ndarray) -> np.ndarray:
    pca = PCA(n_components=2, random_state=42)
    return pca.fit_transform(vectors)


def project_tsne(vectors: np.ndarray, perplexity: int = 10) -> np.ndarray:
    perp = min(perplexity, max(2, len(vectors) - 1))   # safety clamp
    tsne = TSNE(
        n_components=2,
        perplexity=perp,
        n_iter=1000,
        random_state=42,
        init="pca",
    )
    return tsne.fit_transform(vectors)


def scatter_plot(ax, coords, words, labels, title: str):
    """Draw annotated scatter on given Axes."""
    groups = list(GROUP_COLORS.keys())

    for group in groups:
        idx = [i for i, l in enumerate(labels) if l == group]
        if not idx:
            continue
        xs = coords[idx, 0]
        ys = coords[idx, 1]
        ax.scatter(xs, ys, c=GROUP_COLORS[group], s=80, label=group, alpha=0.85, edgecolors="white", linewidth=0.5)
        for i in idx:
            ax.annotate(
                words[i],
                (coords[i, 0], coords[i, 1]),
                fontsize=7.5,
                alpha=0.85,
                xytext=(4, 4),
                textcoords="offset points",
            )

    ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel("Dimension 1")
    ax.set_ylabel("Dimension 2")
    ax.legend(loc="best", fontsize=7, framealpha=0.7)
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.set_facecolor("#f9f9f9")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    os.makedirs(VIS_DIR, exist_ok=True)

    print("=" * 60)
    print("TASK 4 — VISUALIZATION")
    print("=" * 60)

    cbow_wv, sg_wv = load_models()

    # Filter words present in each model
    cbow_words, cbow_labels, cbow_vecs = filter_vocab_words(cbow_wv, WORD_GROUPS)
    sg_words,   sg_labels,   sg_vecs   = filter_vocab_words(sg_wv,   WORD_GROUPS)

    print(f"\nWords found in CBOW vocab : {len(cbow_words)}")
    print(f"Words found in SG vocab   : {len(sg_words)}")

    if len(cbow_words) < 4 or len(sg_words) < 4:
        print("\nWARNING: Very few words found in vocabulary.")
        print("Make sure your corpus contains IIT Jodhpur domain text.")
        print("Check WORD_GROUPS in task4_visualization.py and adjust words.")

    # ── PCA ───────────────────────────────────────────────────
    print("\nProjecting with PCA ...")
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    fig.suptitle(
        "PCA Projection of Word Embeddings (IIT Jodhpur Corpus)",
        fontsize=15, fontweight="bold", y=1.01,
    )

    if len(cbow_vecs) >= 2:
        scatter_plot(axes[0], project_pca(cbow_vecs), cbow_words, cbow_labels, "CBOW — PCA")
    else:
        axes[0].set_title("CBOW — PCA (insufficient vocab)")

    if len(sg_vecs) >= 2:
        scatter_plot(axes[1], project_pca(sg_vecs), sg_words, sg_labels, "Skip-gram — PCA")
    else:
        axes[1].set_title("Skip-gram — PCA (insufficient vocab)")

    plt.tight_layout()
    pca_path = os.path.join(VIS_DIR, "pca_comparison.png")
    plt.savefig(pca_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved → {pca_path}")

    # ── t-SNE ─────────────────────────────────────────────────
    print("Projecting with t-SNE (may take ~30 s) ...")
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    fig.suptitle(
        "t-SNE Projection of Word Embeddings (IIT Jodhpur Corpus)",
        fontsize=15, fontweight="bold", y=1.01,
    )

    if len(cbow_vecs) >= 4:
        scatter_plot(axes[0], project_tsne(cbow_vecs), cbow_words, cbow_labels, "CBOW — t-SNE")
    else:
        axes[0].set_title("CBOW — t-SNE (insufficient vocab)")

    if len(sg_vecs) >= 4:
        scatter_plot(axes[1], project_tsne(sg_vecs), sg_words, sg_labels, "Skip-gram — t-SNE")
    else:
        axes[1].set_title("Skip-gram — t-SNE (insufficient vocab)")

    plt.tight_layout()
    tsne_path = os.path.join(VIS_DIR, "tsne_comparison.png")
    plt.savefig(tsne_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved → {tsne_path}")

    # ── Interpretation ─────────────────────────────────────────
    print("""
── Interpretation ──────────────────────────────────────
  PCA (linear): Shows global structure quickly but loses
  non-linear relationships. Clusters may overlap more.

  t-SNE (non-linear): Better at preserving local structure
  — words used in similar contexts appear as tight clusters.
  More "honest" about semantic neighbourhood.

  CBOW vs Skip-gram differences:
  • Skip-gram tends to place rare, domain-specific words
    (e.g., 'dissertation', 'syllabus') more accurately.
  • CBOW clusters frequent co-occurring words together
    tightly because it averages context vectors.
  • Academic domain words (phd, research, lab) should
    cluster together in both but Skip-gram typically
    shows tighter intra-group distances.
────────────────────────────────────────────────────────
    """)


if __name__ == "__main__":
    main()