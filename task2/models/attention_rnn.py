"""
Architecture: Embedding → LSTM → Causal Bahdanau Attention → FC Output

At each step t, attention scores are computed over all PAST hidden states
(causal: positions 0..t only). This prevents repetition loops during generation.

The model exposes two forward methods:
  forward()       — full sequence, used during training
  forward_step()  — single step with external history buffer, used during generation
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class AttentionRNN(nn.Module):
    def __init__(self, vocab_size, embed_size=64, hidden_size=256,
                 num_layers=1, dropout=0.3):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers  = num_layers

        self.embedding = nn.Embedding(vocab_size, embed_size, padding_idx=0)
        self.lstm = nn.LSTM(embed_size, hidden_size, num_layers,
                            batch_first=True,
                            dropout=dropout if num_layers > 1 else 0.0)

        # Bahdanau attention parameters
        self.attn_Wh = nn.Linear(hidden_size, hidden_size, bias=False)
        self.attn_Ws = nn.Linear(hidden_size, hidden_size, bias=False)
        self.attn_v  = nn.Linear(hidden_size, 1,           bias=False)

        self.fc_combine = nn.Linear(hidden_size * 2, hidden_size)
        self.fc_out     = nn.Linear(hidden_size, vocab_size)
        self.dropout    = nn.Dropout(dropout)

    # ------------------------------------------------------------------
    def _attend(self, history, query):
        """
        history : (B, t, H)  — all past hidden states
        query   : (B, 1, H)  — current hidden state
        Returns   context (B, H), weights (B, t)
        """
        energy  = self.attn_v(torch.tanh(
            self.attn_Wh(history) + self.attn_Ws(query)
        )).squeeze(-1)                              # (B, t)
        weights = F.softmax(energy, dim=-1)
        context = torch.bmm(weights.unsqueeze(1), history).squeeze(1)  # (B, H)
        return context, weights

    # ------------------------------------------------------------------
    def forward(self, x, hidden=None):
        """Training: full sequence with causal attention at each position."""
        emb = self.dropout(self.embedding(x))
        lstm_out, hidden = self.lstm(emb, hidden)   # (B, T, H)

        logits_list = []
        for t in range(lstm_out.size(1)):
            h_t     = lstm_out[:, t,    :]          # (B, H)
            past    = lstm_out[:, :t+1, :]          # (B, t+1, H)  causal
            ctx, _  = self._attend(past, h_t.unsqueeze(1))
            combined = torch.tanh(self.fc_combine(
                torch.cat([h_t, ctx], dim=-1)))     # (B, H)
            logits_list.append(self.fc_out(self.dropout(combined)).unsqueeze(1))

        return torch.cat(logits_list, dim=1), hidden   # (B, T, V)

    # ------------------------------------------------------------------
    def forward_step(self, x, hidden, history):
        """
        Generation: one step at a time.
        x       : (1, 1) — current char index
        hidden  : LSTM state tuple
        history : list of (1, H) tensors — past hidden states

        Returns logit (1, V), new hidden, updated history
        """
        emb = self.embedding(x)
        out, hidden = self.lstm(emb, hidden)        # (1, 1, H)
        h_t = out[:, 0, :]                          # (1, H)
        history.append(h_t)

        all_h   = torch.stack(history, dim=1)       # (1, t+1, H)
        ctx, _  = self._attend(all_h, h_t.unsqueeze(1))
        combined = torch.tanh(self.fc_combine(
            torch.cat([h_t, ctx], dim=-1)))
        logit = self.fc_out(combined)               # (1, V)
        return logit, hidden, history

    # ------------------------------------------------------------------
    def init_hidden(self, batch_size, device):
        return (torch.zeros(self.num_layers, batch_size, self.hidden_size, device=device),
                torch.zeros(self.num_layers, batch_size, self.hidden_size, device=device))

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)