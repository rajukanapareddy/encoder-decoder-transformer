import torch
import torch.nn as nn


class SummaryHead(nn.Module):
    def __init__(self, d_model, vocab_size):
        super().__init__()
        self.fc = nn.Linear(d_model, vocab_size)

    def forward(self, x):
        logits = self.fc(x)
        return logits, None   # keep interface same


class KeywordHead(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.fc = nn.Linear(d_model, 1)

    def forward(self, x):
        return self.fc(x).squeeze(-1)