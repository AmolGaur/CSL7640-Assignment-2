"""
Architecture: Embedding → Bidirectional LSTM → Projection → FC Output

Key design choices to prevent the overfitting seen with hidden=256, layers=2:
  - hidden_size=128  (was 256)
  - num_layers=1     (was 2)
  - dropout=0.5      (was 0.3)
  - embed_size=32    (was 64)

For generation: sync_forward_weights() copies the forward half of the BiLSTM
into a separate unidirectional lstm_fwd, which is used by forward_generate().
"""
import torch
import torch.nn as nn


class BLSTM(nn.Module):
    def __init__(self, vocab_size, embed_size=32, hidden_size=128,
                 num_layers=1, dropout=0.5):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers  = num_layers

        self.embedding = nn.Embedding(vocab_size, embed_size, padding_idx=0)

        # Bidirectional LSTM — used during training
        self.lstm = nn.LSTM(embed_size, hidden_size, num_layers,
                            batch_first=True, bidirectional=True,
                            dropout=dropout if num_layers > 1 else 0.0)

        # Forward-only LSTM — used during generation (weights copied post-training)
        self.lstm_fwd = nn.LSTM(embed_size, hidden_size, num_layers,
                                batch_first=True, bidirectional=False,
                                dropout=0.0)

        self.projection = nn.Linear(hidden_size * 2, hidden_size)
        self.dropout    = nn.Dropout(dropout)
        self.fc         = nn.Linear(hidden_size, vocab_size)

    # ------------------------------------------------------------------
    def sync_forward_weights(self):
        """Copy forward-direction weights from BiLSTM → lstm_fwd (call after training)."""
        with torch.no_grad():
            for layer in range(self.num_layers):
                for w in ['weight_ih', 'weight_hh', 'bias_ih', 'bias_hh']:
                    src = getattr(self.lstm,     f'{w}_l{layer}')
                    dst = getattr(self.lstm_fwd, f'{w}_l{layer}')
                    dst.copy_(src)

    # ------------------------------------------------------------------
    def forward(self, x, hidden=None):
        """Training pass — full BiLSTM."""
        emb = self.dropout(self.embedding(x))
        out, hidden = self.lstm(emb, hidden)
        out = torch.relu(self.projection(out))
        return self.fc(self.dropout(out)), hidden

    def forward_generate(self, x, hidden=None):
        """Generation pass — forward-only LSTM, no dropout."""
        emb = self.embedding(x)
        out, hidden = self.lstm_fwd(emb, hidden)
        return self.fc(out), hidden

    # ------------------------------------------------------------------
    def init_hidden(self, batch_size, device):
        n = self.num_layers * 2
        return (torch.zeros(n, batch_size, self.hidden_size, device=device),
                torch.zeros(n, batch_size, self.hidden_size, device=device))

    def init_hidden_fwd(self, batch_size, device):
        n = self.num_layers
        return (torch.zeros(n, batch_size, self.hidden_size, device=device),
                torch.zeros(n, batch_size, self.hidden_size, device=device))

    def count_parameters(self):
        return sum(p.numel() for name, p in self.named_parameters()
                   if p.requires_grad and not name.startswith('lstm_fwd'))