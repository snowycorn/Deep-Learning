import os
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import numpy as np
from torchvision import tv_tensors
from torchvision.transforms import v2

class MirrorPadding(object):
    def __init__(self, padding_size=92):
        self.padding_size = padding_size

    def __call__(self, image, mask):
        # image: [C, H, W], mask: [H, W]
        # 只有影像需要 Mirror Padding，Mask 不需要 (因為它是 Ground Truth)
        image = torch.nn.functional.pad(
            image, 
            (self.padding_size, self.padding_size, self.padding_size, self.padding_size), 
            mode='reflect'
        )
        return image, mask

class OxfordPetDataset(Dataset):
    def __init__(self, root, split_file, transform=None, mode="train"):
        self.root = root
        
        self.images_dir = os.path.join(root, "images")
        self.masks_dir = os.path.join(root, "annotations", "trimaps")
        
        if not os.path.exists(split_file):
            raise ValueError(f"Split file {split_file} not found.")
            
        self.file_names = self._load_split(split_file)
        
        self.transform = transform
        self.default_transform = v2.Compose([
            v2.ToDtype(torch.float32, scale=True),
        ])

        self.mode = mode
                
    def __len__(self):
        return len(self.file_names)
        
    def __getitem__(self, idx):
        img_name = self.file_names[idx]
        img_path = os.path.join(self.images_dir, f"{img_name}.jpg")
        mask_path = os.path.join(self.masks_dir, f"{img_name}.png")
        
        # open image and mask
        image = Image.open(img_path).convert("RGB")
        orig_size = (image.size[1], image.size[0])  # PIL .size = (W, H) → convert to (H, W)
        mask = Image.open(mask_path).convert("L")
    
        # 宣告身份
        image = tv_tensors.Image(image)
        mask = tv_tensors.Mask(mask)

        # apply transform
        if self.transform is not None:
            image, mask = self.transform(image, mask)
        else:
            image, mask = self.default_transform(image, mask)

        if self.mode == "test":
            return image, img_name, orig_size

        # preprocess mask
        mask = self._preprocess_mask(mask)

        return image, mask

    def _load_split(self, split_file):
        # 在初始化時就檢查檔案是否存在
        file_names = []
        with open(split_file, "r") as f:
            for line in f:
                name = line.split()[0]
                # 專業做法：檢查 image/mask 是否同時存在
                img_p = os.path.join(self.images_dir, f"{name}.jpg")
                mask_p = os.path.join(self.masks_dir, f"{name}.png")
                if os.path.exists(img_p) and os.path.exists(mask_p):
                    file_names.append(name)
        return file_names

    @staticmethod
    def _preprocess_mask(mask: torch.Tensor) -> torch.Tensor:
        """
        Standard Oxford Pet Trimap labels: 1: Foreground, 2: Background, 3: Border
        Spec: Foreground (1) -> 1, All others (2, 3) -> 0
        """
        binary_mask = (mask == 1).float()
            
        return binary_mask


def get_dataloader(root, split_file, batch_size=16, shuffle=False, transform=None, mode="train"):
    dataset = OxfordPetDataset(root, split_file=split_file, transform=transform, mode=mode)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=4 if os.cpu_count() > 4 else 0)


if __name__ == "__main__":
    # Verification script
    root_path = "/media/tesla/D/chihyi/Deep-Learning/lab2/dataset/oxford-iiit-pet"
    
    try:
        train_split = os.path.join(root_path, "train.txt")
        test_split = os.path.join(root_path, "test_unet.txt")
        
        transform = v2.Compose([
            v2.RandomResizedCrop(size=(388, 388), scale=(0.5, 1.0)),
            v2.RandomHorizontalFlip(p=0.5),
            v2.RandomRotation(degrees=15),
            # 這裡會把 Image 縮放至 [0, 1]，但 Mask 保持原值 (例如 1.0, 2.0, 3.0)
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            MirrorPadding(padding_size=92)
        ])

        train_dataset = OxfordPetDataset(root_path, split_file=train_split, transform=transform)
        test_dataset = OxfordPetDataset(root_path, split_file=test_split, transform=transform)
        
        print(f"Train samples: {len(train_dataset)}")
        print(f"Test samples: {len(test_dataset)}")
        
        img, mask = train_dataset[0]
        print(f"Image shape: {img.shape}")
        print(f"Mask shape: {mask.shape}")
        print(f"Mask unique values: {torch.unique(mask)}")
        
        assert torch.all((mask == 0) | (mask == 1))
        
        print("Dataset implementation verified successfully!")
        
    except Exception as e:
        print(f"Verification failed: {e}")
