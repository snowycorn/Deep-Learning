"""
train.py — Training script for UNet / ResNet34-UNet on Oxford-IIIT Pet segmentation.
Please place the split .txt file in dataset/oxford-iiit-pet/

Usage:
    python src/train.py --root /path/to/oxford-iiit-pet (train UNet with the default setting)

    python src/train.py --model resnet34_unet --epochs 100 --batch_size 32 \
        --img_size 512 \
        --BCE_weight 0.5 \
        --root /path/to/oxford-iiit-pet

Saved checkpoints: ../saved_models/<model_name>_<timestamp>_best.pth
"""

import os
import sys
import argparse
import random
import logging
from datetime import datetime
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision.transforms import v2

# Ensure src/ is on the path
sys.path.insert(0, os.path.dirname(__file__))

from oxford_pet import get_dataloader, MirrorPadding
from evaluate import evaluate
from models.unet import UNet
from models.resnet_34_unet import ResNet34_UNet


# ─── Logging setup ────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ─── Transform ────────────────────────────────────────────────────────────────

def build_transform(img_size: int, model_name: str, mode: str):
    """v2 transform pipeline for training images + masks."""
    transforms = []

    # resize or crop
    if mode == "train":
        if model_name == "unet":
            # transforms.append(v2.RandomResizedCrop(size=(img_size, img_size), scale=(0.95, 1.05)))
            transforms.append(v2.Resize((img_size, img_size)))
        else:
            transforms.append(v2.RandomResizedCrop(size=(img_size, img_size), scale=(0.5, 1.0)))
    else:
        transforms.append(v2.Resize((img_size, img_size)))
    
    # data augmentation: flip and rotation
    if mode == "train":
        transforms.append(v2.RandomAffine(degrees=15, translate=(0.05, 0.05)))
        transforms.append(v2.RandomHorizontalFlip(p=0.5))

    # uint8 to float32
    transforms.append(v2.ToDtype(torch.float32, scale=True))

    # only image
    if mode == "train":
        transforms.append(v2.ColorJitter(0.2, 0.2, 0.2))

    transforms.append(v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]))

    if model_name == "unet":
        transforms.append(MirrorPadding(padding_size=92))

    return v2.Compose(transforms)



# ─── Custom Loss Function ─────────────────────────────────────────────────────

class DiceLoss(nn.Module):
    def __init__(self, smooth=1e-6):
        super(DiceLoss, self).__init__()
        self.smooth = smooth

    def forward(self, pred, target):
        # pred: [B, 1, H, W] Logits, target: [B, 1, H, W] float
        pred = torch.sigmoid(pred)
        
        # 展平處理
        pred = pred.view(-1)
        target = target.view(-1)
        
        intersection = (pred * target).sum()
        dice = (2. * intersection + self.smooth) / (pred.sum() + target.sum() + self.smooth)
        return 1 - dice

class BCEDiceLoss(nn.Module):
    def __init__(self, bce_weight=0.5):
        super(BCEDiceLoss, self).__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss()
        self.bce_weight = bce_weight

    def forward(self, pred, target):
        # 確保 target 是 float 且維度一致 [B, 1, H, W]
        if target.ndim == 3:
            target = target.unsqueeze(1)
        target = target.float()
        
        bce_loss = self.bce(pred, target)
        dice_loss = self.dice(pred, target)
        return self.bce_weight * bce_loss + (1 - self.bce_weight) * dice_loss


def train_one_epoch(model, dataloader, criterion, optimizer, device, model_name, epoch, epochs):
    model.train()
    total_loss = 0.0

    pbar = tqdm(dataloader, desc=f"Epoch [{epoch:3d}/{epochs}] train", leave=False,
                dynamic_ncols=True)
    for images, masks in pbar:
        images = images.to(device)
        masks  = masks.to(device)

        optimizer.zero_grad()
        logits = model(images)

        loss = criterion(logits, masks)

        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        pbar.set_postfix(loss=f"{loss.item():.4f}")

    return total_loss / len(dataloader)


def train(model, train_loader, val_loader, criterion, optimizer, scheduler,
          device, model_name, epochs, img_size, save_dir):
    """
    Full training loop with:
    - Per-epoch validation
    - Best-model checkpointing (by val Dice)
    - Learning-rate scheduling (ReduceLROnPlateau on val loss)
    """
    os.makedirs(save_dir, exist_ok=True)
    best_dice = 0.0
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_path = os.path.join(save_dir, f"{model_name}_{timestamp}_best.pth")

    epoch_bar = tqdm(range(1, epochs + 1), desc="Training", dynamic_ncols=True)
    for epoch in epoch_bar:
        train_loss = train_one_epoch(model, train_loader, criterion,
                                     optimizer, device, model_name, epoch, epochs)

        val_metrics = evaluate(model, val_loader, criterion, device)
        val_loss = val_metrics["loss"]
        val_dice = val_metrics["dice"]

        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]["lr"]

        epoch_bar.set_postfix(
            train_loss=f"{train_loss:.4f}",
            val_loss=f"{val_loss:.4f}",
            dice=f"{val_dice:.4f}",
            lr=f"{current_lr:.1e}",
        )

        # Save best checkpoint
        if val_dice > best_dice:
            best_dice = val_dice
            checkpoint = {
                "model_name": model_name,
                "img_size": img_size,
                "in_channels": 3,
                "out_channels": 1,
                "val_dice": best_dice,
                "model_state_dict": model.state_dict(),
            }
            torch.save(checkpoint, save_path)
            tqdm.write(f"✓ [{epoch:3d}/{epochs}] New best → dice={best_dice:.4f}  saved: {save_path}")

    log.info(f"Training complete. Best val Dice = {best_dice:.4f}")
    return best_dice


def parse_args():
    parser = argparse.ArgumentParser(description="Train UNet/ResNet34_UNet on Oxford-IIIT Pet")
    parser.add_argument("--model", default="unet", choices=["unet", "resnet34_unet"])
    parser.add_argument("--root", default="dataset/oxford-iiit-pet",
                        help="Path to dataset root containing images/ and annotations/")
    parser.add_argument("--img_size", type=int, default=260, help="Resize H and W before feeding to model")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--BCE_weight", type=float, default=1)
    parser.add_argument("--save_dir", default=os.path.join(os.path.dirname(__file__), "..", "saved_models"),
                        help="Directory to save model checkpoints")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"Device: {device} | Model: {args.model} | Img size: {args.img_size}")

    train_loader = get_dataloader(
        root=args.root, 
        split_file=os.path.join(args.root, 'train.txt'), 
        batch_size=args.batch_size,
        shuffle=True,
        transform=build_transform(img_size=args.img_size, model_name=args.model, mode="train")
    )
    
    val_loader = get_dataloader(
        root=args.root,
        split_file=os.path.join(args.root, 'val.txt'), 
        batch_size=args.batch_size,
        transform=build_transform(img_size=args.img_size, model_name=args.model, mode="val")
    )

    if args.model == "unet":
        model = UNet(in_channels=3, out_channels=1).to(device)
    elif args.model == "resnet34_unet":
        model = ResNet34_UNet(in_channels=3, out_channels=1).to(device)
    else:
        raise ValueError(f"Unknown model: {args.model!r}. Choose 'unet' or 'resnet34_unet'.")

    criterion = BCEDiceLoss(bce_weight=args.BCE_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)

    train(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        model_name=args.model,
        epochs=args.epochs,
        img_size=args.img_size,
        save_dir=os.path.abspath(args.save_dir),
    )


if __name__ == "__main__":
    main()