"""
TASK 1: DATASET PREPARATION
Reads raw text files from data/raw_texts/, preprocesses them,
saves cleaned corpus, prints statistics, and generates a Word Cloud.
"""

import os
import re
import string
import nltk
import matplotlib.pyplot as plt
from wordcloud import WordCloud
from collections import Counter
from nltk.tokenize import word_tokenize

# Download required NLTK data
nltk.download("punkt", quiet=True)
nltk.download("stopwords", quiet=True)
nltk.download("punkt_tab", quiet=True)
from nltk.corpus import stopwords

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
RAW_DATA_DIR = "data/raw_texts"
CORPUS_FILE  = "corpus.txt"
WORDCLOUD_FILE = "wordcloud.png"

STOP_WORDS = set(stopwords.words("english"))

# ─────────────────────────────────────────────
# HELPER FUNCTIONS
# ─────────────────────────────────────────────

def load_raw_texts(directory: str) -> list[tuple[str, str]]:
    """Load all .txt files from directory. Returns list of (filename, text)."""
    documents = []
    if not os.path.exists(directory):
        raise FileNotFoundError(
            f"Directory '{directory}' not found.\n"
            "Please create data/raw_texts/ and add at least 3 .txt files."
        )
    for fname in sorted(os.listdir(directory)):
        if fname.endswith(".txt"):
            fpath = os.path.join(directory, fname)
            with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
                text = f.read()
            documents.append((fname, text))
    if len(documents) < 3:
        print(
            f"WARNING: Only {len(documents)} file(s) found. "
            "At least 3 sources are required."
        )
    return documents


def remove_non_english(text: str) -> str:
    """Keep only ASCII-printable characters (removes Devanagari, etc.)."""
    return text.encode("ascii", errors="ignore").decode("ascii")


def clean_text(text: str) -> str:
    """
    Full preprocessing pipeline:
    1. Remove non-English characters
    2. Lowercase
    3. Remove URLs, emails, numbers
    4. Remove excessive punctuation / boilerplate artifacts
    5. Collapse whitespace
    """
    text = remove_non_english(text)
    text = text.lower()
    # Remove URLs
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    # Remove email addresses
    text = re.sub(r"\S+@\S+", " ", text)
    # Remove digits and standalone numbers
    text = re.sub(r"\b\d+\b", " ", text)
    # Remove punctuation (keep spaces)
    text = text.translate(str.maketrans(string.punctuation, " " * len(string.punctuation)))
    # Collapse multiple spaces / newlines
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize(text: str) -> list[str]:
    """Tokenize and remove stop-words and very short tokens."""
    tokens = word_tokenize(text)
    tokens = [
        t for t in tokens
        if t.isalpha() and t not in STOP_WORDS and len(t) > 2
    ]
    return tokens


def sentences_from_text(text: str) -> list[list[str]]:
    """
    Split cleaned text into sentences using nltk sent_tokenize,
    then tokenize each sentence.
    Returns list of token lists (required format for Word2Vec).
    """
    from nltk.tokenize import sent_tokenize
    # Also split on newlines before passing to sent_tokenize
    raw_sentences = []
    for para in text.split("\n"):
        para = para.strip()
        if para:
            raw_sentences.extend(sent_tokenize(para))
    sentences = []
    for sent in raw_sentences:
        tokens = tokenize(sent)
        if len(tokens) > 2:          # skip nearly-empty sentences
            sentences.append(tokens)
    return sentences


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    os.makedirs("data/raw_texts", exist_ok=True)
    os.makedirs("visualizations", exist_ok=True)

    # 1. Load
    print("=" * 60)
    print("TASK 1 — DATASET PREPARATION")
    print("=" * 60)
    documents = load_raw_texts(RAW_DATA_DIR)
    print(f"\nDocuments loaded : {len(documents)}")
    for fname, text in documents:
        print(f"  • {fname}  ({len(text):,} chars)")

    # 2. Clean & tokenize
    all_sentences = []
    all_tokens    = []
    cleaned_docs  = []

    for fname, raw_text in documents:
        cleaned = clean_text(raw_text)
        cleaned_docs.append(cleaned)
        sents  = sentences_from_text(cleaned)
        all_sentences.extend(sents)
        for sent in sents:
            all_tokens.extend(sent)

    # 3. Save corpus (one sentence per line, space-separated tokens)
    with open(CORPUS_FILE, "w", encoding="utf-8") as f:
        for sent in all_sentences:
            f.write(" ".join(sent) + "\n")
    print(f"\nClean corpus saved → {CORPUS_FILE}")

    # 4. Statistics
    vocab = set(all_tokens)
    freq  = Counter(all_tokens)

    print("\n── Dataset Statistics ──────────────────────────────")
    print(f"  Total documents   : {len(documents)}")
    print(f"  Total sentences   : {len(all_sentences)}")
    print(f"  Total tokens      : {len(all_tokens):,}")
    print(f"  Vocabulary size   : {len(vocab):,}")
    print(f"  Top 20 words      : {freq.most_common(20)}")
    print("────────────────────────────────────────────────────")

    # 5. Word Cloud
    wc = WordCloud(
        width=1200,
        height=600,
        background_color="white",
        colormap="Blues",
        max_words=150,
        collocations=False,
    ).generate_from_frequencies(freq)

    plt.figure(figsize=(14, 7))
    plt.imshow(wc, interpolation="bilinear")
    plt.axis("off")
    plt.title(
        "Word Cloud — IIT Jodhpur Corpus",
        fontsize=18,
        fontweight="bold",
        pad=15,
    )
    plt.tight_layout()
    wc_path = os.path.join("visualizations", WORDCLOUD_FILE)
    plt.savefig(wc_path, dpi=150)
    plt.close()
    print(f"\nWord Cloud saved  → {wc_path}")

    # Return sentences so other scripts can import
    return all_sentences


if __name__ == "__main__":
    main()