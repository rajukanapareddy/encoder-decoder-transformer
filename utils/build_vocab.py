import pandas as pd
from collections import Counter
import pickle


def build_vocab(input_file, vocab_file, vocab_size=50000):

    df = pd.read_csv(input_file)

    counter = Counter()

    print("Building vocabulary from articles...")
    for text in df["article"]:
        counter.update(str(text).split())

    print("Adding summary (highlights) to vocabulary...")
    for text in df["highlights"]:
        counter.update(str(text).split())

    most_common = counter.most_common(vocab_size)

    # Special tokens
    word2idx = {
        "<pad>": 0,
        "<unk>": 1,
        "<sos>": 2,
        "<eos>": 3
    }

    for word, _ in most_common:
        if word not in word2idx:
            word2idx[word] = len(word2idx)

    idx2word = {i: w for w, i in word2idx.items()}

    with open(vocab_file, "wb") as f:
        pickle.dump((word2idx, idx2word), f)

    print("Vocabulary built successfully!")
    print("Total vocab size:", len(word2idx))


if __name__ == "__main__":

    build_vocab(
        "data/processed/train_clean.csv",
        "data/vocab.pkl",
        vocab_size=50000
    )