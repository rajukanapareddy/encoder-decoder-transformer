class Config:

    # dataset paths
    train_path = "data/processed/train_keywords.csv"
    val_path = "data/processed/val_keywords.csv"
    test_path = "data/processed/test_keywords.csv"

    # vocabulary
    vocab_path = "data/vocab.pkl"

    # sequence lengths (optimized)
    src_len = 128
    tgt_len = 32

    # training (balanced for i7 + 16GB RAM)
    batch_size = 16
    num_epochs = 15
    learning_rate = 3e-4

    # transformer (strong but safe)
    d_model = 128
    num_heads = 4
    num_layers = 2

    # special tokens
    pad_idx = 0
    unk_idx = 1
    sos_idx = 2
    eos_idx = 3