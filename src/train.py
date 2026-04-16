import os
import sys
import copy
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms

# Add project root to path so we can import our own modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.dataset import SteelDefectDataset, CLASS_NAMES
from src.model import build_model, unfreeze_all, count_trainable_params


# ── Paths ────────────────────────────────────────────────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_DIR    = os.path.join(PROJECT_ROOT, "archive", "NEU-DET", "train", "images")
VAL_DIR      = os.path.join(PROJECT_ROOT, "archive", "NEU-DET", "validation", "images")
MODEL_DIR    = os.path.join(PROJECT_ROOT, "models")
CHECKPOINT   = os.path.join(MODEL_DIR, "best_model.pth")

# ── Hyperparameters ──────────────────────────────────────────────────────────
BATCH_SIZE   = 32    # number of images processed per step
NUM_EPOCHS_1 = 10    # epochs training only the FC layer (frozen backbone)
NUM_EPOCHS_2 = 10    # epochs fine-tuning the entire network (unfrozen)
LR_HEAD      = 1e-3  # learning rate for FC-only phase
LR_FINETUNE  = 1e-4  # lower LR for full fine-tuning (avoid destroying pretrained weights)
NUM_WORKERS  = 0     # 0 is safest on Windows to avoid multiprocessing issues


def train_one_epoch(model, loader, criterion, optimizer, device):
    """
    Runs one full pass through the training data.
    Returns average loss and accuracy for this epoch.
    """
    model.train()  # tells BatchNorm and Dropout to behave in training mode
    running_loss    = 0.0
    running_correct = 0
    total           = 0

    for images, labels in loader:
        # Move data to the same device as the model (CPU or GPU)
        images, labels = images.to(device), labels.to(device)

        # Step 1: Zero the gradients from the previous batch
        # If we don't do this, gradients accumulate and training breaks
        optimizer.zero_grad()

        # Step 2: Forward pass — get predictions
        outputs = model(images)

        # Step 3: Compute loss — CrossEntropy measures how wrong the predictions are
        loss = criterion(outputs, labels)

        # Step 4: Backward pass — compute gradients for all trainable weights
        loss.backward()

        # Step 5: Optimizer step — update weights using computed gradients
        optimizer.step()

        # Track metrics
        running_loss    += loss.item() * images.size(0)
        preds            = outputs.argmax(dim=1)
        running_correct += (preds == labels).sum().item()
        total           += labels.size(0)

    epoch_loss = running_loss / total
    epoch_acc  = running_correct / total
    return epoch_loss, epoch_acc


def evaluate(model, loader, criterion, device):
    """
    Runs one full pass through the validation data.
    No gradient computation — we are only measuring performance, not training.
    """
    model.eval()  # tells BatchNorm and Dropout to behave in inference mode
    running_loss    = 0.0
    running_correct = 0
    total           = 0

    with torch.no_grad():  # disables gradient tracking to save memory and speed up
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs        = model(images)
            loss           = criterion(outputs, labels)

            running_loss    += loss.item() * images.size(0)
            preds            = outputs.argmax(dim=1)
            running_correct += (preds == labels).sum().item()
            total           += labels.size(0)

    epoch_loss = running_loss / total
    epoch_acc  = running_correct / total
    return epoch_loss, epoch_acc


def run_training():
    # ── Device setup ─────────────────────────────────────────────────────────
    # Use GPU if available, otherwise CPU
    # For this project CPU is fine — ResNet-18 trains in ~30-60 mins on CPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # ── Datasets and DataLoaders ──────────────────────────────────────────────
    train_dataset = SteelDefectDataset(TRAIN_DIR, mode="train")
    val_dataset   = SteelDefectDataset(VAL_DIR,   mode="val")

    print(f"Training images  : {len(train_dataset)}")
    print(f"Validation images: {len(val_dataset)}")

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,  num_workers=NUM_WORKERS)
    val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

    # ── Model ─────────────────────────────────────────────────────────────────
    model = build_model(freeze_backbone=True)
    model = model.to(device)

    total, trainable = count_trainable_params(model)
    print(f"Phase 1 — Training FC layer only")
    print(f"Trainable params: {trainable:,} / {total:,}")

    # ── Loss function ─────────────────────────────────────────────────────────
    # CrossEntropyLoss is standard for multi-class classification
    criterion = nn.CrossEntropyLoss()

    # ── Phase 1: Train only the FC head ──────────────────────────────────────
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LR_HEAD
    )

    # Reduce LR by factor of 0.5 if validation loss doesn't improve for 3 epochs
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)

    best_val_acc  = 0.0
    best_weights  = copy.deepcopy(model.state_dict())

    os.makedirs(MODEL_DIR, exist_ok=True)

    for epoch in range(1, NUM_EPOCHS_1 + 1):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss,   val_acc   = evaluate(model, val_loader, criterion, device)
        scheduler.step(val_loss)
        elapsed = time.time() - t0

        print(f"[Phase1] Epoch {epoch:02d}/{NUM_EPOCHS_1} | "
              f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} | "
              f"Time: {elapsed:.1f}s")

        # Save checkpoint whenever validation accuracy improves
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_weights = copy.deepcopy(model.state_dict())
            torch.save(best_weights, CHECKPOINT)
            print(f"  ✓ New best model saved (val_acc={best_val_acc:.4f})")

    # ── Phase 2: Unfreeze all layers and fine-tune ────────────────────────────
    print(f"\nPhase 2 — Fine-tuning entire network")
    model = unfreeze_all(model)
    total, trainable = count_trainable_params(model)
    print(f"Trainable params: {trainable:,} / {total:,}")

    # Lower learning rate — we don't want to destroy pretrained features
    optimizer = torch.optim.Adam(model.parameters(), lr=LR_FINETUNE)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)

    for epoch in range(1, NUM_EPOCHS_2 + 1):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss,   val_acc   = evaluate(model, val_loader, criterion, device)
        scheduler.step(val_loss)
        elapsed = time.time() - t0

        print(f"[Phase2] Epoch {epoch:02d}/{NUM_EPOCHS_2} | "
              f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} | "
              f"Time: {elapsed:.1f}s")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_weights = copy.deepcopy(model.state_dict())
            torch.save(best_weights, CHECKPOINT)
            print(f"  ✓ New best model saved (val_acc={best_val_acc:.4f})")

    print(f"\nTraining complete. Best validation accuracy: {best_val_acc:.4f}")
    print(f"Best model saved to: {CHECKPOINT}")


if __name__ == "__main__":
    run_training()