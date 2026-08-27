import torch
import torch.nn as nn
from models.attention import MultiHeadAttention


def generate_causal_mask(seq_len, device):
    return torch.tril(torch.ones(seq_len, seq_len, device=device))


class DecoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, dropout=0.1):
        super().__init__()

        self.self_attn = MultiHeadAttention(d_model, num_heads)
        self.norm1 = nn.LayerNorm(d_model)

        self.cross_attn = MultiHeadAttention(d_model, num_heads)
        self.norm2 = nn.LayerNorm(d_model)

        self.ff = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model)
        )
        self.norm3 = nn.LayerNorm(d_model)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x, encoder_output):

        B, T, _ = x.shape

        #  causal mask
        mask = generate_causal_mask(T, x.device)
        mask = mask.unsqueeze(0).unsqueeze(0)

        x = self.norm1(x + self.dropout(self.self_attn(x, x, x, mask)))

        x = self.norm2(x + self.dropout(
            self.cross_attn(x, encoder_output, encoder_output)
        ))

        x = self.norm3(x + self.dropout(self.ff(x)))

        return x


class Decoder(nn.Module):
    def __init__(self, num_layers, d_model, num_heads, dropout=0.1):
        super().__init__()

        self.layers = nn.ModuleList([
            DecoderLayer(d_model, num_heads, dropout)
            for _ in range(num_layers)
        ])

    def forward(self, x, encoder_output):
        for layer in self.layers:
            x = layer(x, encoder_output)
        return x