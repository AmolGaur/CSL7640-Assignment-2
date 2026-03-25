import os, argparse, torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

from utils.dataset        import NameDataset, collate_fn
from models.vanilla_rnn   import VanillaRNN
from models.blstm          import BLSTM
from models.attention_rnn  import AttentionRNN

# ── Hyperparameters ────────────────────────────────────────────────────────────
CONFIG = {
    'vanilla_rnn':   {'embed_size': 64,  'hidden_size': 256, 'num_layers': 1,
                      'lr': 0.003, 'dropout': 0.3},
    'blstm':         {'embed_size': 32,  'hidden_size': 128, 'num_layers': 1,
                      'lr': 0.001, 'dropout': 0.5},
    'attention_rnn': {'embed_size': 64,  'hidden_size': 256, 'num_layers': 1,
                      'lr': 0.002, 'dropout': 0.3},
}
EPOCHS        = 150
BATCH_SIZE    = 32
PATIENCE      = 20   # early stopping patience
# ──────────────────────────────────────────────────────────────────────────────


def get_model(name, vocab_size, cfg, device):
    if name == 'vanilla_rnn':
        m = VanillaRNN(vocab_size, cfg['embed_size'], cfg['hidden_size'],
                       cfg['num_layers'], cfg['dropout'])
    elif name == 'blstm':
        m = BLSTM(vocab_size, cfg['embed_size'], cfg['hidden_size'],
                  cfg['num_layers'], cfg['dropout'])
    elif name == 'attention_rnn':
        m = AttentionRNN(vocab_size, cfg['embed_size'], cfg['hidden_size'],
                         cfg['num_layers'], cfg['dropout'])
    return m.to(device)


def run_epoch(model, loader, optimizer, criterion, device, train=True):
    model.train() if train else model.eval()
    total_loss = 0.0
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for inputs, targets, _ in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            hidden = model.init_hidden(inputs.size(0), device)
            if train:
                optimizer.zero_grad()
            logits, _ = model(inputs, hidden)
            loss = criterion(logits.reshape(-1, logits.size(-1)),
                             targets.reshape(-1))
            if train:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
            total_loss += loss.item()
    return total_loss / len(loader)


def save_checkpoint(model, model_name, dataset, cfg, val_loss):
    if model_name == 'blstm':
        model.sync_forward_weights()
    torch.save({
        'model_state': model.state_dict(),
        'vocab_size':  dataset.vocab_size,
        'char2idx':    dataset.char2idx,
        'idx2char':    dataset.idx2char,
        'cfg':         cfg,
        'val_loss':    val_loss,
    }, f'checkpoints/{model_name}_best.pt')


def train(model_name):
    device  = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dataset = NameDataset('data/TrainingNames.txt')
    cfg     = CONFIG[model_name]

    val_size   = max(1, int(0.1 * len(dataset)))
    train_size = len(dataset) - val_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size],
                                    generator=torch.Generator().manual_seed(42))

    train_loader = DataLoader(train_ds, BATCH_SIZE, shuffle=True,  collate_fn=collate_fn)
    val_loader   = DataLoader(val_ds,   BATCH_SIZE, shuffle=False, collate_fn=collate_fn)

    model     = get_model(model_name, dataset.vocab_size, cfg, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg['lr'], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                    optimizer, patience=10, factor=0.5, verbose=False)
    criterion = nn.CrossEntropyLoss(ignore_index=dataset.pad_idx)

    print(f"\n{'='*60}")
    print(f"  Model  : {model_name}")
    print(f"  Params : {model.count_parameters():,}")
    print(f"  Config : {cfg}")
    print(f"  Device : {device}")
    print(f"{'='*60}")

    os.makedirs('checkpoints', exist_ok=True)
    best_val  = float('inf')
    no_improve = 0

    for epoch in range(1, EPOCHS + 1):
        tr_loss  = run_epoch(model, train_loader, optimizer, criterion, device, train=True)
        val_loss = run_epoch(model, val_loader,   optimizer, criterion, device, train=False)
        scheduler.step(val_loss)

        if epoch % 10 == 0:
            print(f"  Epoch {epoch:3d}/{EPOCHS} | "
                  f"Train: {tr_loss:.4f} | Val: {val_loss:.4f}")

        if val_loss < best_val - 1e-5:
            best_val   = val_loss
            no_improve = 0
            save_checkpoint(model, model_name, dataset, cfg, best_val)
        else:
            no_improve += 1
            if no_improve >= PATIENCE:
                print(f"  Early stop at epoch {epoch} (no improvement for {PATIENCE} epochs)")
                break

    print(f"  ✓ Best Val Loss: {best_val:.4f} → checkpoints/{model_name}_best.pt\n")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model',
                        choices=['vanilla_rnn', 'blstm', 'attention_rnn', 'all'],
                        default='all')
    args = parser.parse_args()
    models = (['vanilla_rnn', 'blstm', 'attention_rnn']
              if args.model == 'all' else [args.model])
    for m in models:
        train(m)