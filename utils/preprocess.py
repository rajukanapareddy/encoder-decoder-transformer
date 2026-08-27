import pandas as pd
import re
import os


def clean_text(text):

    text = str(text).lower()
    text = re.sub(r"\n", " ", text)
    text = re.sub(r"[^a-zA-Z0-9\s]", "", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def preprocess(input_path, output_path, sample_size=None):

    df = pd.read_csv(input_path)

    df = df[["article", "highlights"]]

    df = df.dropna()

    # Only sample when requested
    if sample_size:
        df = df.sample(sample_size)

    df["article"] = df["article"].apply(clean_text)
    df["highlights"] = df["highlights"].apply(clean_text)

    os.makedirs("data/processed", exist_ok=True)

    df.to_csv(output_path, index=False)

    print("Saved:", output_path)


if __name__ == "__main__":

    preprocess(
    "data/raw/train.csv",
    "data/processed/train_clean.csv",
    sample_size=50000
)

preprocess(
    "data/raw/validation.csv",
    "data/processed/val_clean.csv",
    sample_size=5000
)

preprocess(
    "data/raw/test.csv",
    "data/processed/test_clean.csv",
    sample_size=5000
)