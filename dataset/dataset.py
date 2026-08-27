import torch
from torch.utils.data import Dataset
import pandas as pd


class TextDataset(Dataset):

    def __init__(self, file_path, tokenizer, src_len=256, tgt_len=64):

        self.data = pd.read_csv(file_path)

        self.tokenizer = tokenizer

        self.src_len = src_len
        self.tgt_len = tgt_len


    def __len__(self):
        return len(self.data)


    def __getitem__(self, idx):

        article = self.data.iloc[idx]["article"]
        summary = self.data.iloc[idx]["highlights"]
        keywords = str(self.data.iloc[idx]["keywords"]).split()

        src = self.tokenizer.encode(article, self.src_len)
        tgt = self.tokenizer.encode(summary, self.tgt_len)

        keyword_labels = [0] * self.src_len

        tokens = article.split()

        for i, token in enumerate(tokens[:self.src_len]):

            if token in keywords:
                keyword_labels[i] = 1

        return (
            torch.tensor(src),
            torch.tensor(tgt),
            torch.tensor(keyword_labels)
        )