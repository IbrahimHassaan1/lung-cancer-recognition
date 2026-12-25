# train.py
import os
import argparse
from datetime import datetime
from tqdm import tqdm

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, accuracy_score, confusion_matrix, roc_curve, precision_recall_curve
import matplotlib.pyplot as plt
from torch.utils.tensorboard import SummaryWriter

from torch.amp import autocast, GradScaler   # NEW AMP API

from models import Simple3DCNN, ResNet3D18
from dataset import PatchNpyDataset
from utils import set_seed, save_checkpoint


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", type=str, default="patch_dataset")
    p.add_argument("--labels_csv", type=str, default="patch_dataset/labels.csv")
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--patch_size", type=int, default=64)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out_dir", type=str, default="runs/exp1")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--model", type=str, default="simple", choices=["simple", "resnet18"])
    return p.parse_args()


# ---------------------------------------------------------
# Confusion Matrix helper (save + tensorboard)
# ---------------------------------------------------------
def plot_confusion_matrix(cm, out_file):
    plt.figure(figsize=(4, 4))
    plt.imshow(cm, cmap="Blues")
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.colorbar()
    plt.tight_layout()
    plt.savefig(out_file)
    plt.close()


# ---------------------------------------------------------
# TRAINING
# ---------------------------------------------------------
def train_one_epoch(model, loader, optimizer, criterion, device, scaler):
    model.train()
    losses, preds, targets = [], [], []

    for xb, yb in tqdm(loader, desc="Train", leave=False):
        xb, yb = xb.to(device), yb.to(device)

        optimizer.zero_grad()

        with autocast(device_type=device.type):
            logits = model(xb).view(-1)
            loss = criterion(logits, yb)

        # AMP (works only on GPU)
        if device.type == "cuda":
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        losses.append(loss.item())
        probs = torch.sigmoid(logits).detach().cpu().numpy()
        preds.extend(probs.tolist())
        targets.extend(yb.cpu().numpy().tolist())

    avg_loss = float(np.mean(losses))
    auc = roc_auc_score(targets, preds) if len(set(targets)) > 1 else 0.0
    acc = accuracy_score((np.array(targets) > 0.5), (np.array(preds) > 0.5))

    return avg_loss, auc, acc, preds, targets


# ---------------------------------------------------------
# VALIDATION
# ---------------------------------------------------------
def validate(model, loader, criterion, device):
    model.eval()
    losses, preds, targets = [], [], []

    with torch.no_grad():
        for xb, yb in tqdm(loader, desc="Val", leave=False):
            xb, yb = xb.to(device), yb.to(device)

            with autocast(device_type=device.type):
                logits = model(xb).view(-1)
                loss = criterion(logits, yb)

            losses.append(loss.item())
            probs = torch.sigmoid(logits).detach().cpu().numpy()
            preds.extend(probs.tolist())
            targets.extend(yb.cpu().numpy().tolist())

    avg_loss = float(np.mean(losses))
    auc = roc_auc_score(targets, preds) if len(set(targets)) > 1 else 0.0
    acc = accuracy_score((np.array(targets) > 0.5), (np.array(preds) > 0.5))

    return avg_loss, auc, acc, preds, targets


# ---------------------------------------------------------
# Plot ROC + PR curve at END
# ---------------------------------------------------------
def plot_final_evaluation(all_targets, all_preds, out_dir):
    fpr, tpr, _ = roc_curve(all_targets, all_preds)
    precision, recall, _ = precision_recall_curve(all_targets, all_preds)

    # ROC
    plt.figure()
    plt.plot(fpr, tpr)
    plt.title("ROC Curve")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.grid(True)
    plt.savefig(os.path.join(out_dir, "ROC_curve.png"))
    plt.close()

    # PR
    plt.figure()
    plt.plot(recall, precision)
    plt.title("Precision-Recall Curve")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.grid(True)
    plt.savefig(os.path.join(out_dir, "PR_curve.png"))
    plt.close()


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------
def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    pin_mem = torch.cuda.is_available()
    writer = SummaryWriter(log_dir=args.out_dir)

    # Split CSV
    import pandas as pd
    df = pd.read_csv(args.labels_csv).sample(frac=1, random_state=args.seed)
    n = len(df); ntrain = int(0.8 * n)

    train_csv = os.path.join(args.out_dir, "train_labels.csv")
    val_csv = os.path.join(args.out_dir, "val_labels.csv")
    df.iloc[:ntrain].to_csv(train_csv, index=False)
    df.iloc[ntrain:].to_csv(val_csv, index=False)

    train_ds = PatchNpyDataset(args.data_root, train_csv)
    val_ds = PatchNpyDataset(args.data_root, val_csv)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers, pin_memory=pin_mem)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.workers, pin_memory=pin_mem)

    # Model
    model = Simple3DCNN(1, 16).to(device) if args.model == "simple" else ResNet3D18(1).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, "min", 0.5, patience=3)
    criterion = nn.BCEWithLogitsLoss()
    scaler = GradScaler(device.type)

    best_val_auc = 0.0
    all_val_preds, all_val_targets = [], []

    # -----------------------
    # Training Loop
    # -----------------------
    for epoch in range(1, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs}")

        train_loss, train_auc, train_acc, _, _ = train_one_epoch(
            model, train_loader, optimizer, criterion, device, scaler
        )

        val_loss, val_auc, val_acc, val_preds, val_targets = validate(
            model, val_loader, criterion, device
        )

        all_val_preds.extend(val_preds)
        all_val_targets.extend(val_targets)

        # Logs
        print(f"Train: loss={train_loss:.4f} auc={train_auc:.4f} acc={train_acc:.4f}")
        print(f" Val:  loss={val_loss:.4f} auc={val_auc:.4f} acc={val_acc:.4f}")

        writer.add_scalar("Loss/train", train_loss, epoch)
        writer.add_scalar("Loss/val", val_loss, epoch)
        writer.add_scalar("AUC/train", train_auc, epoch)
        writer.add_scalar("AUC/val", val_auc, epoch)
        writer.add_scalar("Accuracy/train", train_acc, epoch)
        writer.add_scalar("Accuracy/val", val_acc, epoch)
        writer.add_scalar("LR", optimizer.param_groups[0]["lr"], epoch)

        # Confusion Matrix
        cm = confusion_matrix((np.array(val_targets) > 0.5), (np.array(val_preds) > 0.5))
        cm_path = os.path.join(args.out_dir, f"confmat_epoch{epoch:03d}.png")
        plot_confusion_matrix(cm, cm_path)
        writer.add_image("ConfusionMatrix", plt.imread(cm_path), epoch, dataformats="HWC")

        scheduler.step(val_loss)

        # Checkpoint
        ckpt_path = os.path.join(args.out_dir, f"epoch{epoch:03d}.pt")
        save_checkpoint({"epoch": epoch, "model": model.state_dict(),
                         "optimizer": optimizer.state_dict(),
                         "val_auc": val_auc}, ckpt_path)

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_path = os.path.join(args.out_dir, "best_model.pt")
            save_checkpoint({"epoch": epoch, "model": model.state_dict()}, best_path)
            print("🔥 NEW BEST MODEL SAVED!")

    writer.close()

    # ---------------------------------------------------
    # FINAL EVALUATION PLOTS (ROC + PR curves)
    # ---------------------------------------------------
    plot_final_evaluation(all_val_targets, all_val_preds, args.out_dir)
    print("\n🎉 Final evaluation plots saved (ROC + PR curves).")


if __name__ == "__main__":
    main()
