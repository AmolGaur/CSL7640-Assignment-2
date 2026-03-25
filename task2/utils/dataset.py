import torch
from torch.utils.data import Dataset

class NameDataset(Dataset):
    """
    Loads names from a text file and builds character-level vocabulary.
    Each name is converted to a sequence of character indices.
    A special EOS token marks the end of each name.
    """
    def __init__(self, filepath):
        with open(filepath, 'r', encoding='utf-8') as f:
            self.names = [line.strip().lower() for line in f if line.strip()]

        # Build vocabulary: all unique characters + special tokens
        all_chars = set(''.join(self.names))
        self.chars = sorted(all_chars)
        self.chars = ['<PAD>', '<SOS>', '<EOS>'] + self.chars

        self.char2idx = {c: i for i, c in enumerate(self.chars)}
        self.idx2char = {i: c for c, i in self.char2idx.items()}
        self.vocab_size = len(self.chars)
        self.pad_idx = self.char2idx['<PAD>']
        self.sos_idx = self.char2idx['<SOS>']
        self.eos_idx = self.char2idx['<EOS>']

    def __len__(self):
        return len(self.names)

    def __getitem__(self, idx):
        name = self.names[idx]
        # Input:  <SOS> + name characters
        # Target: name characters + <EOS>
        input_seq  = [self.sos_idx] + [self.char2idx[c] for c in name]
        target_seq = [self.char2idx[c] for c in name] + [self.eos_idx]
        return torch.tensor(input_seq), torch.tensor(target_seq)


def collate_fn(batch):
    """Pads sequences in a batch to the same length."""
    inputs, targets = zip(*batch)
    input_padded  = torch.nn.utils.rnn.pad_sequence(inputs,  batch_first=True, padding_value=0)
    target_padded = torch.nn.utils.rnn.pad_sequence(targets, batch_first=True, padding_value=0)
    lengths = torch.tensor([len(s) for s in inputs])
    return input_padded, target_padded, lengths