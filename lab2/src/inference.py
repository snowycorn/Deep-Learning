"""
inference.py — Run trained UNet / ResNet34-UNet on the Oxford-IIIT Pet test set with trained checkpoint
and produce a Kaggle submission CSV with RLE-encoded binary masks.

Usage
─────
python src/inference.py \
    --checkpoint saved_models/unet_20260327_123456_best.pth \
    --root       /path/to/oxford-iiit-pet \
    --output     submission.csv
"""

import os
import sys
import csv
import argparse

import torch
import torch.nn.functional as F
import numpy as np
from torchvision.transforms import v2
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(__file__))

from models.unet import UNet
from models.resnet_34_unet import ResNet34_UNet
from oxford_pet import MirrorPadding, get_dataloader
from utils import mask_to_rle

def build_transform(img_size: int, model_name: str):
    """v2 transform pipeline for training images + masks."""
    transforms = [
        v2.Resize((img_size, img_size)),
        v2.ToDtype(torch.float32, scale=True), 
        v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
    if model_name == "unet":
        transforms.append(MirrorPadding(padding_size=92))
    return v2.Compose(transforms)

def load_model(ckpt: dict):
    model_name = ckpt.get("model_name")

    if model_name == "unet":
        model = UNet(in_channels=ckpt["in_channels"], out_channels=ckpt["out_channels"])
    elif model_name == "resnet34_unet":
        model = ResNet34_UNet(in_channels=ckpt["in_channels"], out_channels=ckpt["out_channels"])
    else:
        raise ValueError(f"Unknown model_name in checkpoint: {model_name!r}")

    model.load_state_dict(ckpt["model_state_dict"])
    return model, model_name

def inference(model, test_loader, device, output):
    with open(output, "w", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["image_id", "encoded_mask"])

        model.eval()

        pbar = tqdm(test_loader, desc=f"Testing", dynamic_ncols=True)
        with torch.no_grad():
            for images, image_ids, orig_sizes in pbar:
                images = images.to(device)          # [B, 3, img_size, img_size]

                logits = model(images)                  # [B, 1, out_H, out_W]

                orig_H_list, orig_W_list = orig_sizes

                for i in range(logits.shape[0]):
                    oH = orig_H_list[i].item()
                    oW = orig_W_list[i].item()

                    # resize mask back to original image dimensions
                    logits_resized = F.interpolate(
                        logits[i].unsqueeze(0),  # [1, 1, out_H, out_W] — take i-th sample
                        size=(oH, oW),
                        mode="bilinear",
                        align_corners=False,
                    ).squeeze()  # [oH, oW]

                    pred_resized = (torch.sigmoid(logits_resized) > 0.5).cpu().numpy().astype(np.uint8)

                    rle = mask_to_rle(pred_resized)
                    writer.writerow([image_ids[i], rle])

def parse_args():
    parser = argparse.ArgumentParser(description="Run inference and produce Kaggle submission CSV")
    parser.add_argument("--checkpoint", required=True,
                   help="Path to .pth checkpoint (must contain 'model_name' key)")
    parser.add_argument("--root", default="dataset/oxford-iiit-pet",
                   help="Dataset root dir")
    parser.add_argument("--split_file",default=None,
                   help="Override test split txt (default: auto-select by model)")
    parser.add_argument("--output",  default="submission.csv",
                   help="Output CSV path")
    return parser.parse_args()


# ─── main ──────────────────────────────────────────────────────
def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ── Load model ────────────────────────────────────────────────────────────
    ckpt = torch.load(args.checkpoint, map_location=device)
    model, model_name = load_model(ckpt)
    model.to(device)
    print(f"Loaded {model_name} from {args.checkpoint}")
    best_dice = ckpt["val_dice"]
    print(f"Best validation dice score: {best_dice}")

    # ── Choose test split file ────────────────────────────────────────────────
    default_split = {
        "unet": "test_unet.txt",
        "resnet34_unet": "test_res_unet.txt",
    }
    split_file = args.split_file or os.path.join(
        args.root, default_split.get(model_name, "test_unet.txt")
    )
    print(f"Test split: {split_file}")

    # ── Load Test Dataset ──────────────────────────────────
    img_size = ckpt["img_size"]
    print(f"img_size: {img_size}")
    test_loader = get_dataloader(
        root=args.root, 
        split_file=split_file,
        batch_size=1,
        transform=build_transform(img_size, model_name),
        mode="test"
    )

    # ── Inference + CSV writing ───────────────────────────────────────────────
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)

    inference(
        model=model,
        test_loader=test_loader,
        device=device,
        output=args.output
    )

    print(f"Saved predictions → {args.output}")

if __name__ == "__main__":
    main()
