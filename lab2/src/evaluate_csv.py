import os
import argparse
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

def rle_to_mask(rle_str, shape):
    """
    Converts rle string to binary mask of given shape.
    shape is (H, W).
    """
    mask = np.zeros(shape[0] * shape[1], dtype=np.uint8)
    if pd.isna(rle_str) or not str(rle_str).strip():
        return mask.reshape(shape, order='F')
    
    s = str(rle_str).split()
    starts = np.array(s[0::2], dtype=int) - 1
    lengths = np.array(s[1::2], dtype=int)
    ends = starts + lengths
    
    for lo, hi in zip(starts, ends):
        mask[lo:hi] = 1
        
    return mask.reshape(shape, order='F')

def dice_score(pred, true, epsilon=1e-6):
    tp = np.sum(pred * true)
    return (2.0 * tp + epsilon) / (np.sum(pred) + np.sum(true) + epsilon)

def main():
    parser = argparse.ArgumentParser(description="Evaluate CSV against Ground Truth masks")
    parser.add_argument("--csv", type=str, required=True, help="Path to the inference CSV file")
    parser.add_argument("--dataset_root", type=str, default="/media/tesla/D/chihyi/Deep-Learning/lab2/dataset/oxford-iiit-pet", help="Root directory of the dataset")
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    
    if 'image_id' not in df.columns or 'encoded_mask' not in df.columns:
        # Support fallback if headers are different, like 'ImageId' and 'EncodedPixels'
        if 'ImageId' in df.columns and 'EncodedPixels' in df.columns:
            df = df.rename(columns={'ImageId': 'image_id', 'EncodedPixels': 'encoded_mask'})
        else:
            print("Error: CSV must contain 'image_id' and 'encoded_mask' columns.")
            return

    masks_dir = os.path.join(args.dataset_root, "annotations", "trimaps")
    
    dice_scores = []
    
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Evaluating"):
        img_id = row['image_id']
        rle_str = row['encoded_mask']
        
        mask_path = os.path.join(masks_dir, f"{img_id}.png")
        if not os.path.exists(mask_path):
            print(f"Warning: {mask_path} not found. Skipping.")
            continue
            
        truth_pil = Image.open(mask_path).convert("L")
        truth_np = np.array(truth_pil)
        
        # Ground truth formulation based on oxford_pet.py: 1 -> foreground, else -> background
        truth_binary = (truth_np == 1).astype(np.uint8)
        
        shape = truth_binary.shape
        
        pred_binary = rle_to_mask(rle_str, shape)
        
        score = dice_score(pred_binary, truth_binary)
        dice_scores.append(score)
        
    if len(dice_scores) == 0:
        print("No valid samples evaluated.")
        return
        
    mean_dice = np.mean(dice_scores)
    print(f"\nEvaluated {len(dice_scores)} samples.")
    print(f"Average Dice Score: {mean_dice:.6f}")

if __name__ == "__main__":
    main()
