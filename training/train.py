import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import random

from dataset.dataset import TextDataset
from models.transformer import MultiTaskTransformer
from utils.config import Config
from utils.tokenizer import SimpleTokenizer


def main():

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

   
    # Tokenizer
    tokenizer = SimpleTokenizer()
    tokenizer.load_vocab(Config.vocab_path)

  
    # Datasets
    train_dataset = TextDataset(
        Config.train_path,
        tokenizer,
        Config.src_len,
        Config.tgt_len
    )

    val_dataset = TextDataset(
        Config.val_path,
        tokenizer,
        Config.src_len,
        Config.tgt_len
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=Config.batch_size,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=Config.batch_size,
        num_workers=0
    )

    
    # Model
    model = MultiTaskTransformer(
        vocab_size=len(tokenizer.word2idx),
        d_model=Config.d_model,
        num_heads=Config.num_heads,
        num_layers=Config.num_layers
    ).to(device)

    
    # Optimizer & Scheduler
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=Config.learning_rate,
        weight_decay=1e-5   # prevents overfitting
    )

    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=1,
        gamma=0.9
    )

   
    # Loss Functions
    summary_loss_fn = nn.CrossEntropyLoss(
        ignore_index=Config.pad_idx,
        label_smoothing=0.1
    )

    keyword_loss_fn = nn.BCEWithLogitsLoss()

   
    # Training Config
    patience = 2
    no_improve = 0
    best_val_loss = float("inf")

    print("Training started...")

    
    # Training Loop
    for epoch in range(Config.num_epochs):

        teacher_forcing_ratio = max(0.2, 0.8 - (0.05 * epoch))
        
        model.train()
        total_loss = 0

        for step, (src, tgt, keyword_labels) in enumerate(train_loader):

            src = src.to(device)
            tgt = tgt.to(device)
            keyword_labels = keyword_labels.to(device).float()

            # ---------------------------
            # Teacher Forcing
            # ---------------------------
            if random.random() < teacher_forcing_ratio:
                tgt_input = tgt[:, :-1]
            else:
                tgt_input = tgt[:, :-1]

            tgt_output = tgt[:, 1:]

            
            # Forward
         
            summary_logits, keyword_logits = model(src, tgt_input)

            vocab_size = summary_logits.shape[-1]

            # Loss
           
            summary_loss = summary_loss_fn(
                summary_logits.reshape(-1, vocab_size),
                tgt_output.reshape(-1)
            )

            keyword_loss = keyword_loss_fn(
                keyword_logits,
                keyword_labels
            )

            loss = summary_loss + 0.1 * keyword_loss

            
            # Backpropagation
         
            optimizer.zero_grad()

            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

            optimizer.step()

            total_loss += loss.item()

           
            # Logging
         
            if step % 100 == 0:
                print(
                    f"Epoch {epoch+1} Step {step} | "
                    f"Loss: {loss.item():.4f}"
                )

        train_loss = total_loss / len(train_loader)

    
        # Validation
       
        model.eval()
        val_loss = 0

        with torch.no_grad():
            for src, tgt, keyword_labels in val_loader:

                src = src.to(device)
                tgt = tgt.to(device)
                keyword_labels = keyword_labels.to(device).float()

                tgt_input = tgt[:, :-1]
                tgt_output = tgt[:, 1:]

                summary_logits, keyword_logits = model(src, tgt_input)

                vocab_size = summary_logits.shape[-1]

                summary_loss = summary_loss_fn(
                    summary_logits.reshape(-1, vocab_size),
                    tgt_output.reshape(-1)
                )

                keyword_loss = keyword_loss_fn(
                    keyword_logits,
                    keyword_labels
                )

                loss = summary_loss + 0.2 * keyword_loss
                val_loss += loss.item()

        val_loss /= len(val_loader)

        print(
            f"Epoch {epoch+1}/{Config.num_epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f}"
        )

        
        # Save Best Model
    
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), "best_model.pt")
            print(" Best model saved")
            no_improve = 0
        else:
            no_improve += 1

       
        # Early Stopping
       
        if no_improve >= patience:
            print("Early stopping triggered")
            break

        scheduler.step()

    print("Training finished")


# Entry Point

if __name__ == "__main__":
    main()