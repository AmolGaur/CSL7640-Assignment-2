# evaluate.py  — top-level evaluation runner
from utils.evaluate import evaluate_model
from models.vanilla_rnn  import VanillaRNN
from models.blstm         import BLSTM
from models.attention_rnn import AttentionRNN
import torch

MODELS = ['vanilla_rnn', 'blstm', 'attention_rnn']

def print_param_counts():
    """Load each checkpoint and print parameter counts."""
    device = torch.device('cpu')
    print("\n── Trainable Parameters ─────────────────────────")
    for m_name in MODELS:
        try:
            ckpt = torch.load(f'checkpoints/{m_name}_best.pt', map_location=device)
            cfg  = ckpt['cfg']
            vs   = ckpt['vocab_size']
            if m_name == 'vanilla_rnn':
                model = VanillaRNN(vs, cfg['embed_size'], cfg['hidden_size'], cfg['num_layers'], cfg['dropout'])
            elif m_name == 'blstm':
                model = BLSTM(vs, cfg['embed_size'], cfg['hidden_size'], cfg['num_layers'], cfg['dropout'])
            elif m_name == 'attention_rnn':
                model = AttentionRNN(vs, cfg['embed_size'], cfg['hidden_size'], cfg['num_layers'], cfg['dropout'])
            model.load_state_dict(ckpt['model_state'])
            print(f"  {m_name:<20}: {model.count_parameters():>10,} params")
        except FileNotFoundError:
            print(f"  {m_name:<20}: checkpoint not found")

def main():
    print_param_counts()

    print("\n── Quantitative Evaluation ──────────────────────")
    header = f"{'Model':<20} {'Total':>7} {'Unique':>7} {'Novelty%':>10} {'Diversity':>10} {'AvgLen':>8}"
    print(header)
    print("─" * len(header))

    results = []
    for m_name in MODELS:
        try:
            r = evaluate_model(m_name)
            results.append(r)
            print(f"  {r['model']:<18} {r['total_generated']:>7} {r['unique']:>7} "
                  f"{r['novelty_rate']:>9.2f}% {r['diversity']:>10.4f} {r['avg_name_length']:>8.2f}")
        except FileNotFoundError:
            print(f"  {m_name:<18}  generated file not found — run generate.py first")

    # Save to CSV
    if results:
        import csv
        with open('evaluation_results.csv', 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=results[0].keys())
            writer.writeheader()
            writer.writerows(results)
        print("\n  Results saved to evaluation_results.csv")

    # Print sample names for qualitative analysis
    print("\n── Generated Samples (first 10 per model) ───────")
    for m_name in MODELS:
        try:
            with open(f'generated/{m_name}_names.txt') as f:
                names = [l.strip() for l in f if l.strip()][:10]
            print(f"\n  {m_name}:")
            print("   ", ', '.join(names))
        except FileNotFoundError:
            pass

if __name__ == '__main__':
    main()