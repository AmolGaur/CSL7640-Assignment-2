import os, argparse, torch
import torch.nn.functional as F

from models.vanilla_rnn   import VanillaRNN
from models.blstm          import BLSTM
from models.attention_rnn  import AttentionRNN

MAX_LEN = 20


# ── Loader ─────────────────────────────────────────────────────────────────────
def load_model(model_name, device):
    ckpt = torch.load(f'checkpoints/{model_name}_best.pt',
                      map_location=device, weights_only=False)
    cfg, vs = ckpt['cfg'], ckpt['vocab_size']

    if model_name == 'vanilla_rnn':
        model = VanillaRNN(vs, cfg['embed_size'], cfg['hidden_size'],
                           cfg['num_layers'], cfg['dropout'])
    elif model_name == 'blstm':
        model = BLSTM(vs, cfg['embed_size'], cfg['hidden_size'],
                      cfg['num_layers'], cfg['dropout'])
    elif model_name == 'attention_rnn':
        model = AttentionRNN(vs, cfg['embed_size'], cfg['hidden_size'],
                             cfg['num_layers'], cfg['dropout'])

    model.load_state_dict(ckpt['model_state'])
    # lstm_fwd weights are already synced inside the checkpoint (done during save)
    model.to(device).eval()
    return model, ckpt['char2idx'], ckpt['idx2char']


# ── Generation helpers ─────────────────────────────────────────────────────────
def _sample(logits, temperature):
    logits = logits / max(temperature, 1e-6)
    return torch.multinomial(F.softmax(logits, dim=-1), 1).item()


def _gen_vanilla(model, char2idx, idx2char, device, temperature):
    sos, eos, pad = char2idx['<SOS>'], char2idx['<EOS>'], char2idx['<PAD>']
    inp    = torch.tensor([[sos]], device=device)
    hidden = model.init_hidden(1, device)
    name   = []
    with torch.no_grad():
        for _ in range(MAX_LEN):
            logits, hidden = model(inp, hidden)
            idx = _sample(logits[0, -1], temperature)
            if idx == eos: break
            if idx not in (pad, sos):
                name.append(idx2char[idx])
            inp = torch.tensor([[idx]], device=device)
    return ''.join(name).capitalize()


def _gen_blstm(model, char2idx, idx2char, device, temperature):
    """Uses forward_generate() — forward-only LSTM, correct hidden shape."""
    sos, eos, pad = char2idx['<SOS>'], char2idx['<EOS>'], char2idx['<PAD>']
    inp    = torch.tensor([[sos]], device=device)
    hidden = model.init_hidden_fwd(1, device)     # (num_layers, 1, hidden)
    name   = []
    with torch.no_grad():
        for _ in range(MAX_LEN):
            logits, hidden = model.forward_generate(inp, hidden)
            idx = _sample(logits[0, -1], temperature)
            if idx == eos: break
            if idx not in (pad, sos):
                name.append(idx2char[idx])
            inp = torch.tensor([[idx]], device=device)
    return ''.join(name).capitalize()


def _gen_attention(model, char2idx, idx2char, device, temperature):
    """Uses forward_step() with accumulating history buffer."""
    sos, eos, pad = char2idx['<SOS>'], char2idx['<EOS>'], char2idx['<PAD>']
    inp     = torch.tensor([[sos]], device=device)
    hidden  = model.init_hidden(1, device)
    history = []
    name    = []
    with torch.no_grad():
        for _ in range(MAX_LEN):
            logit, hidden, history = model.forward_step(inp, hidden, history)
            idx = _sample(logit[0], temperature)
            if idx == eos: break
            if idx not in (pad, sos):
                name.append(idx2char[idx])
            inp = torch.tensor([[idx]], device=device)
    return ''.join(name).capitalize()


_GEN = {
    'vanilla_rnn':   _gen_vanilla,
    'blstm':         _gen_blstm,
    'attention_rnn': _gen_attention,
}


# ── Main ───────────────────────────────────────────────────────────────────────
def generate_names(model_name, n=200, temperature=0.8):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model, char2idx, idx2char = load_model(model_name, device)
    gen_fn = _GEN[model_name]

    names, attempts = [], 0
    while len(names) < n:
        attempts += 1
        if attempts > n * 30:
            print(f"  Warning: only produced {len(names)} valid names.")
            break
        name = gen_fn(model, char2idx, idx2char, device, temperature)
        if 2 <= len(name) <= 18:
            names.append(name)

    os.makedirs('generated', exist_ok=True)
    path = f'generated/{model_name}_names.txt'
    with open(path, 'w') as f:
        f.write('\n'.join(names))

    print(f"[{model_name}] {len(names)} names → {path}")
    print("  Samples:", ', '.join(names[:10]))
    return names


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model',
                        choices=['vanilla_rnn', 'blstm', 'attention_rnn', 'all'],
                        default='all')
    parser.add_argument('--n',    type=int,   default=200)
    parser.add_argument('--temp', type=float, default=0.8)
    args = parser.parse_args()

    models = (['vanilla_rnn', 'blstm', 'attention_rnn']
              if args.model == 'all' else [args.model])
    for m in models:
        generate_names(m, args.n, args.temp)