import os
import torch
import copy
from tqdm import tqdm
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pad_sequence
# and any other imports you need, e.g.:
# from MLPAttentionMIL import EmbeddingMILDataset, collate_fn_pad, AttentionMIL



def lr_sweep(model, train_loader, val_loader, base_optimizer_cls, lr_list,
             device, criterion=None, epochs=1, batches_per_epoch=50,
             weight_decay=0.0, use_amp=False, grad_accum_steps=1):
    """
    Quick LR sweep. Returns list of (lr, train_loss, val_loss, val_acc, roc_auc(optional)).
    - model: nn.Module (already constructed)
    - train_loader, val_loader: DataLoader (collate must match model)
    - base_optimizer_cls: optimizer class, e.g., torch.optim.Adam
    - lr_list: iterable of learning rates to try
    - device: torch.device
    - criterion: loss (default CrossEntropyLoss)
    - epochs: number of epochs to run per LR (small, e.g., 1)
    - batches_per_epoch: max batches to use per epoch (use smaller for speed)
    - weight_decay: optimizer weight decay
    - use_amp: bool, use torch.amp if available
    - grad_accum_steps: for effective batch size control
    """
    if criterion is None:
        criterion = nn.CrossEntropyLoss()
    results = []
    model.to(device)
    # save initial weights to reset between runs
    initial_state = copy.deepcopy(model.state_dict())

    for lr in lr_list:
        # reset weights
        model.load_state_dict(initial_state)
        optimizer = base_optimizer_cls(model.parameters(), lr=lr, weight_decay=weight_decay)
        scaler = torch.amp.GradScaler() if (use_amp and device.type == "cuda") else None

        # training loop (short)
        model.train()
        train_loss = 0.0
        train_samples = 0
        step = 0
        for epoch in range(epochs):
            for xb, yb, lengths in tqdm(train_loader, desc=f"LR {lr} train", leave=False):
                xb = xb.to(device)
                yb = yb.to(device)
                lengths = lengths.to(device)
                if scaler is not None:
                    with torch.amp.autocast(device_type=device.type):
                        logits = model(xb, lengths)
                        loss = criterion(logits, yb) / grad_accum_steps
                    scaler.scale(loss).backward()
                else:
                    logits = model(xb, lengths)
                    loss = criterion(logits, yb) / grad_accum_steps
                    loss.backward()

                if (step + 1) % grad_accum_steps == 0:
                    if scaler is not None:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                        optimizer.step()
                    optimizer.zero_grad()

                bs = yb.size(0)
                train_loss += loss.item() * grad_accum_steps * bs
                train_samples += bs

                step += 1
                if step >= batches_per_epoch:
                    break
            if step >= batches_per_epoch:
                break

        train_loss = train_loss / max(1, train_samples)

        # quick evaluation on val (full or partial)
        model.eval()
        total_loss = 0.0
        total_samples = 0
        correct = 0
        with torch.no_grad():
            for xb, yb, lengths, _ in tqdm(train_loader, desc=f"LR {lr} train", leave=False):
                xb = xb.to(device)
                yb = yb.to(device)
                lengths = lengths.to(device)

                logits = model(xb, lengths)
                loss = criterion(logits, yb)
                bs = yb.size(0)
                total_loss += loss.item() * bs
                total_samples += bs
                preds = torch.argmax(logits, dim=1)
                correct += (preds == yb).sum().item()
                # limit val samples for speed if desired:
                if total_samples >= 2000:
                    break

        val_loss = total_loss / max(1, total_samples)
        val_acc = correct / max(1, total_samples)

        results.append((lr, train_loss, val_loss, val_acc))
        print(f"LR {lr:.2e} -> train_loss {train_loss:.4f}, val_loss {val_loss:.4f}, val_acc {val_acc:.4f}")

    # restore original weights
    model.load_state_dict(initial_state)
    return results

# Example usage:
# model = AttentionMIL(INPUT_DIM, HIDDEN_DIM, OUTPUT_DIM, dropout_p=0.0)
# train_loader = DataLoader(train_ds, batch_size=..., collate_fn=..., num_workers=0)
# val_loader = DataLoader(val_ds, batch_size=..., collate_fn=..., num_workers=0)
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# lr_list = [1e-3, 5e-4, 1e-4, 5e-5, 2e-5, 1e-5]
# sweep_results = lr_sweep(model, train_loader, val_loader, torch.optim.Adam, lr_list,
#                         device, criterion=nn.CrossEntropyLoss(), epochs=1,
#                         batches_per_epoch=100, weight_decay=1e-5, use_amp=True)

# after the lr_sweep(...) definition add:

if __name__ == "__main__":
    from MLPAttentionMIL import AttentionMIL, EmbeddingMILDataset, collate_fn_pad, INPUT_DIM, HIDDEN_DIM, OUTPUT_DIM

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_ds = EmbeddingMILDataset("metadata_preprocessed_multiscale.csv", "embeddings_npy", split="train")
    val_ds = EmbeddingMILDataset("metadata_preprocessed_multiscale.csv", "embeddings_npy", split="test")  # or val

    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True, collate_fn=collate_fn_pad, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False, collate_fn=collate_fn_pad, num_workers=0)

    model = AttentionMIL(INPUT_DIM, HIDDEN_DIM, OUTPUT_DIM, dropout_p=0.0)

    lr_list = [1e-3, 5e-4, 1e-4, 5e-5, 2e-5, 1e-5]
    results = lr_sweep(model, train_loader, val_loader, torch.optim.Adam, lr_list,
                       device, criterion=torch.nn.CrossEntropyLoss(),
                       epochs=2, batches_per_epoch=150, weight_decay=1e-5,
                       use_amp=(torch.cuda.is_available()), grad_accum_steps=1)

    print("Sweep results:\n", results)
