"""
dataset.py — Synthetic text dataset for training and benchmarking.
Generates random token sequences with deterministic labels.
Replace with a real dataset (e.g., HuggingFace datasets) for production use.
"""

import torch
from torch.utils.data import Dataset


class SyntheticTextDataset(Dataset):
    """
    Synthetic tokenized text dataset.
    Simulates a real NLP classification task without external dependencies.

    Args:
        size:        Number of samples
        seq_len:     Sequence length (tokens)
        vocab_size:  Vocabulary size
        num_classes: Number of classification labels
        seed:        Random seed for reproducibility
    """

    def __init__(
        self,
        size: int = 50000,
        seq_len: int = 128,
        vocab_size: int = 30522,
        num_classes: int = 10,
        seed: int = 42,
    ):
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.input_ids = torch.randint(
            1, vocab_size, (size, seq_len), generator=gen
        )
        # Label derived from token sum modulo num_classes — deterministic
        self.labels = (self.input_ids.sum(dim=1) % num_classes).long()

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        return self.input_ids[idx], self.labels[idx]
