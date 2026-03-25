"""
run_all.py  —  Master runner
Executes all four tasks in order.
Usage:  python run_all.py
"""

import subprocess
import sys

TASKS = [
    ("TASK 1 — Dataset Preparation",  "task1_prepare_data.py"),
    ("TASK 2 — Model Training",        "task2_train_models.py"),
    ("TASK 3 — Semantic Analysis",     "task3_semantic_analysis.py"),
    ("TASK 4 — Visualization",         "task4_visualization.py"),
]

def run(script: str):
    result = subprocess.run([sys.executable, script], check=True)
    return result.returncode


if __name__ == "__main__":
    print("╔══════════════════════════════════════════════════════╗")
    print("║    WORD2VEC — IIT JODHPUR  |  Full Pipeline          ║")
    print("╚══════════════════════════════════════════════════════╝\n")

    for title, script in TASKS:
        print(f"\n{'▶ ' + title:═<60}")
        try:
            run(script)
            print(f"  ✓ {title} completed.")
        except subprocess.CalledProcessError as e:
            print(f"  ✗ {title} FAILED (exit code {e.returncode}). Fix errors and re-run.")
            sys.exit(1)

    print("\n\n╔══════════════════════════════════════════════════════╗")
    print("║   ALL TASKS COMPLETE  ✓                               ║")
    print("╚══════════════════════════════════════════════════════╝")
    print("""
  Output files:
    corpus.txt                ← cleaned corpus
    training_results.csv      ← model hyperparameter table
    nearest_neighbors.csv     ← top-5 neighbours per word
    analogy_results.csv       ← analogy experiment results
    visualizations/
      wordcloud.png           ← Task 1
      pca_comparison.png      ← Task 4
      tsne_comparison.png     ← Task 4
    models/
      CBOW_*.model            ← saved CBOW models
      SG_*.model              ← saved Skip-gram models
    """)