import torch
import torch.nn as nn
from tqdm import tqdm

@torch.no_grad()
def calculate_metrics(logits, masks):
    preds = (torch.sigmoid(logits) > 0.5).float()

    tp = (preds * masks).sum().item()
    positive = (preds.sum() + masks.sum()).item()
    
    return tp, positive

def dice_score(total_tp, total_positive, epsilon=1e-6):
    return (2. * total_tp + epsilon) / (total_positive + epsilon)


def evaluate(model, dataloader, criterion, device):
    """
    Evaluate model on the given dataloader.

    Args:
        model:      nn.Module
        dataloader: DataLoader for validation/test split
        criterion:  loss function (CrossEntropyLoss or BCEWithLogitsLoss)
        device:     torch.device

    Returns:
        dict with keys: loss, dice
    """
    model.eval()

    total_loss = 0.0
    total_tp = 0
    total_positive = 0

    with torch.no_grad():
        pbar = tqdm(dataloader, desc=f"Validate", leave=False, dynamic_ncols=True)
        for images, masks in pbar:
            images = images.to(device)  # [B, C, H, W]  float32
            masks = masks.to(device)    # [B, H, W] float (0 or 1)

            logits = model(images)      # [B, out_c, H, W]
            out_channels = logits.shape[1]

            # ── Loss ──────────────────────────────────────────────
            # BCE GT format: torch.float32, (B, 1, H, W)
            loss = criterion(logits, masks)
            total_loss += loss.item()

            # ── Dice Score ────────────────────────────────────────
            tp, positive = calculate_metrics(logits, masks)
            total_tp += tp
            total_positive += positive

    avg_loss = total_loss / len(dataloader)
    dice = dice_score(total_tp, total_positive)

    return {
        "loss": avg_loss,
        "dice": dice
    }