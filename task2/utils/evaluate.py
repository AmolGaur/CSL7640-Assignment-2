def load_names(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        return [line.strip().lower() for line in f if line.strip()]

def novelty_rate(generated_names, training_names):
    """% of generated names NOT in the training set."""
    training_set = set(training_names)
    novel = sum(1 for n in generated_names if n.lower() not in training_set)
    return (novel / len(generated_names)) * 100 if generated_names else 0.0

def diversity_score(generated_names):
    """Unique names / total generated names."""
    if not generated_names:
        return 0.0
    return len(set(n.lower() for n in generated_names)) / len(generated_names)

def evaluate_model(model_name, training_file='data/TrainingNames.txt'):
    gen_file = f'generated/{model_name}_names.txt'
    training_names  = load_names(training_file)
    generated_names = load_names(gen_file)

    nov  = novelty_rate(generated_names, training_names)
    div  = diversity_score(generated_names)
    avg_len = sum(len(n) for n in generated_names) / len(generated_names) if generated_names else 0

    return {
        'model':          model_name,
        'total_generated': len(generated_names),
        'unique':         len(set(n.lower() for n in generated_names)),
        'novelty_rate':   round(nov, 2),
        'diversity':      round(div, 4),
        'avg_name_length': round(avg_len, 2),
    }