import torch
import torch.nn as nn

from models.embedding import EmbeddingLayer
from models.encoder import Encoder
from models.decoder import Decoder
from models.heads import SummaryHead, KeywordHead


class MultiTaskTransformer(nn.Module):

    def __init__(self,
                 vocab_size,
                 d_model=128,
                 num_heads=4,
                 num_layers=2,
                 max_len=256):

        super().__init__()

        self.embedding = EmbeddingLayer(vocab_size, d_model, max_len)

        self.encoder = Encoder(num_layers, d_model, num_heads)
        self.decoder = Decoder(num_layers, d_model, num_heads)

        self.summary_head = SummaryHead(d_model, vocab_size)
        self.keyword_head = KeywordHead(d_model)

    def forward(self, src, tgt):

        src_embed = self.embedding(src)
        tgt_embed = self.embedding(tgt)

        encoder_output = self.encoder(src_embed)

        decoder_output = self.decoder(tgt_embed, encoder_output)

        summary_logits, _ = self.summary_head(decoder_output)

        keyword_logits = self.keyword_head(encoder_output)

        return summary_logits, keyword_logits