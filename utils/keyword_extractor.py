from sklearn.feature_extraction.text import TfidfVectorizer
import pandas as pd


def extract_keywords(text, top_k=8):

    vectorizer = TfidfVectorizer(stop_words="english")

    X = vectorizer.fit_transform([text])

    scores = X.toarray()[0]

    words = vectorizer.get_feature_names_out()

    pairs = list(zip(words, scores))

    pairs = sorted(pairs, key=lambda x: x[1], reverse=True)

    keywords = [w for w, s in pairs[:top_k]]

    return keywords


def generate_keyword_dataset(input_file, output_file):

    df = pd.read_csv(input_file)

    df["keywords"] = df["article"].apply(
        lambda x: " ".join(extract_keywords(x))
    )

    df.to_csv(output_file, index=False)

    print("Keyword dataset created:", output_file)


if __name__ == "__main__":

    generate_keyword_dataset(
        "data/processed/train_clean.csv",
        "data/processed/train_keywords.csv"
    )

    generate_keyword_dataset(
        "data/processed/val_clean.csv",
        "data/processed/val_keywords.csv"
    )

    generate_keyword_dataset(
        "data/processed/test_clean.csv",
        "data/processed/test_keywords.csv"
    )