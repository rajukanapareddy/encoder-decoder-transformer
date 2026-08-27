import pickle
import re


class SimpleTokenizer:

    def __init__(self):
        self.word2idx = {}
        self.idx2word = {}

    # -----------------------------
    # Load Vocabulary
    # -----------------------------
    def load_vocab(self, path):
        with open(path, "rb") as f:
            self.word2idx, self.idx2word = pickle.load(f)

    # -----------------------------
    # Clean Text
    # -----------------------------
    def clean(self, text):

        text = str(text).lower()

        # remove newline
        text = re.sub(r"\n", " ", text)

        # remove special characters
        text = re.sub(r"[^a-z0-9 ]", " ", text)

        # remove extra spaces
        text = re.sub(r"\s+", " ", text)

        return text.strip()

    # -----------------------------
    # Encode Text → Token IDs
    # -----------------------------
    def encode(self, text, max_len):

        text = self.clean(text)

        tokens = text.split()

        # convert words to ids
        ids = [
            self.word2idx.get(w, self.word2idx["<unk>"])
            for w in tokens
        ]

        # 🔥 ADD SOS + EOS (CRITICAL FIX)
        ids = [self.word2idx["<sos>"]] + ids[:max_len - 2] + [self.word2idx["<eos>"]]

        # padding
        ids += [self.word2idx["<pad>"]] * (max_len - len(ids))

        return ids

    # -----------------------------
    # Decode Token IDs → Text
    # -----------------------------
    def decode(self, ids):

        words = []

        for i in ids:

            word = self.idx2word.get(int(i), "<unk>")

            # skip special tokens
            if word in ["<pad>", "<sos>", "<eos>"]:
                continue

            words.append(word)

        # 🔥 remove repeated consecutive words
        filtered = []
        for w in words:
            if len(filtered) == 0 or w != filtered[-1]:
                filtered.append(w)

        return " ".join(filtered)