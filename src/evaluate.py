import os
import sys
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.dataset import SteelDefectDataset, CLASS_NAMES
from src.model import build_model

# ── Paths ────────────────────────────────────────────────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VAL_DIR      = os.path.join(PROJECT_ROOT, "archive", "NEU-DET", "validation", "images")
CHECKPOINT   = os.path.join(PROJECT_ROOT, "models", "best_model.pth")
OUTPUT_DIR   = os.path.join(PROJECT_ROOT, "models")


def run_evaluation():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # ── Load validation dataset ───────────────────────────────────────────────
    val_dataset = SteelDefectDataset(VAL_DIR, mode="val")
    val_loader  = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=0)
    print(f"Validation images: {len(val_dataset)}")

    # ── Load model ────────────────────────────────────────────────────────────
    # Build the model architecture first, then load saved weights into it
    # We always save/load state_dict (weights only), not the whole model object
    model = build_model(freeze_backbone=False)
    model.load_state_dict(torch.load(CHECKPOINT, map_location=device))
    model = model.to(device)
    model.eval()
    print(f"Loaded checkpoint: {CHECKPOINT}")

    # ── Run inference on all validation images ────────────────────────────────
    all_preds  = []
    all_labels = []

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            outputs = model(images)
            preds   = outputs.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())

    all_preds  = np.array(all_preds)
    all_labels = np.array(all_labels)

    # ── Classification report ─────────────────────────────────────────────────
    # Shows precision, recall, and F1 score per class
    print("\nClassification Report:")
    print(classification_report(all_labels, all_preds, target_names=CLASS_NAMES))

    # ── Confusion matrix ──────────────────────────────────────────────────────
    # Rows = actual class, Columns = predicted class
    # Perfect model has all values on the diagonal
    cm = confusion_matrix(all_labels, all_preds)

    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES
    )
    plt.title("Confusion Matrix — Steel Surface Defect Classifier", fontsize=14)
    plt.ylabel("Actual Class")
    plt.xlabel("Predicted Class")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()

    cm_path = os.path.join(OUTPUT_DIR, "confusion_matrix.png")
    plt.savefig(cm_path, dpi=150)
    plt.close()
    print(f"Confusion matrix saved to: {cm_path}")


if __name__ == "__main__":
    run_evaluation()