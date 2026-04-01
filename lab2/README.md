# Oxford-IIIT Pet Image Segmentation

This directory contains the training and inference scripts for the semantic segmentation task on the Oxford-IIIT Pet dataset using UNet and ResNet34-UNet architectures.

## Data Preparation
Ensure your dataset is organized as follows with the text split files:
```text
dataset/oxford-iiit-pet/
├── images/
├── annotations/
├── train.txt
├── val.txt
├── test_unet.txt
└── test_res_unet.txt
```

---

## How to Train

Run the `src/train.py` script to train the chosen model. The script evaluates the model on the validation set at the end of each epoch. The best checkpoint (based on the validation Dice score) is automatically saved to the `saved_models/` directory in the format: `<model_name>_<timestamp>_best.pth`.

### 1. Train UNet (Run the Default settings to train my best parameters)
```bash
python src/train.py
```

### 2. Train ResNet34-UNet (Custom settings)
```bash
python src/train.py \
    --model resnet34_unet \
    --img_size 512 \
    --BCE_weight 0.5 
```

**Training Arguments:**
- `--model`: `unet` or `resnet34_unet` (default: `unet`)
- `--root`: Path to the dataset root directory (default: `dataset/oxford-iiit-pet`)
- `--epochs`: Number of epochs to train (default: `100`)
- `--batch_size`: Batch size (default: `32`)
- `--img_size`: Target image resolution for spatial resizing (default: `260`)
- `--lr`: Learning rate (default: `1e-4`)
- `--BCE_weight`: Balance between BCE loss and Dice loss (default: `1.0`)
- `--save_dir`: Directory to save checkpoints (default: `saved_models`)

---

## How to run Inference

The `src/inference.py` script loads a trained model, performs inference on the test set, resizes predictions back to original image dimensions, and generates a Kaggle-compatible CSV with RLE-encoded binary masks.

*(Note: Model configuration properties such as `model_name` and `img_size` are automatically loaded from the `.pth` checkpoint config!)*

### Example Execution
```bash
python src/inference.py \
    --checkpoint saved_models/<your_best_model>.pth 
```

**Inference Arguments:**
- `--checkpoint` **(Required)**: Path to the trained model checkpoint (`.pth` file).
- `--root`: Path to the dataset root directory (default: `dataset/oxford-iiit-pet`).
- `--output`: Filepath to save the prediction output (default: `submission.csv`).