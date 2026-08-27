import pandas as pd
from sklearn.model_selection import train_test_split

def split_dataset(input_path):

    df = pd.read_csv(input_path)

    train, temp = train_test_split(df, test_size=0.2, random_state=42)
    val, test = train_test_split(temp, test_size=0.5, random_state=42)

    train.to_csv("data/processed/train.csv", index=False)
    val.to_csv("data/processed/val.csv", index=False)
    test.to_csv("data/processed/test.csv", index=False)

    print("Train/Val/Test split done.")


if __name__ == "__main__":
    split_dataset("data/processed/cleaned.csv")