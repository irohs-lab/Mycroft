import torch
from torch.utils.data import Dataset
from torchvision.io import read_image
from PIL import Image
import numpy as np
import warnings

# Suppress specific PIL warnings if they become too noisy
warnings.filterwarnings("ignore", "(Possibly )?corrupt EXIF data", UserWarning)

class CustomImageDataset(Dataset):
    def __init__(self, df, transform=None, target_transform=None):
        self.df = df
        self.transform = transform
        self.target_transform = target_transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        # Get image path and label from the DataFrame
        img_path = self.df.iloc[idx]['img_path']
        label = self.df.iloc[idx]['label']

        try:
            # --- Primary Loading Method: torchvision.io.read_image ---
            # This is fast but can be strict about file integrity.
            image = read_image(img_path)
            
        except Exception as e:
            # --- Fallback Logic for Corrupted Images ---
            print(f"!!!!!!!!!!!!!!\n"
                  f"WARNING: read_image failed for: {img_path}\n"
                  f"Error: {e}\n"
                  f"Attempting fallback with Pillow...\n"
                  f"!!!!!!!!!!!!!!")
            
            try:
                # --- Secondary Loading Method: Pillow (PIL) ---
                # This is more robust and can handle more forms of corruption.
                # We open the image and convert it to a NumPy array, then to a PyTorch tensor.
                image_pil = Image.open(img_path).convert("RGB")
                image_np = np.array(image_pil)
                image = torch.from_numpy(image_np).permute(2, 0, 1) # HxWxC -> CxHxW
            
            except Exception as e2:
                # --- Final Fallback: Create a Placeholder Image ---
                # If both methods fail, create a black image to prevent a crash.
                print(f"!!!!!!!!!!!!!!\n"
                      f"CRITICAL: Pillow fallback also failed for: {img_path}\n"
                      f"Error: {e2}\n"
                      f"Replacing with a black placeholder image.\n"
                      f"!!!!!!!!!!!!!!")
                image = torch.zeros((3, 224, 224), dtype=torch.uint8)

        # --- Channel Handling Logic (from your original code) ---
        # If the image is grayscale, convert it to 3 channels by repeating the channel.
        if image.shape[0] == 1:
            image = image.repeat(3, 1, 1)
        # If the image has an alpha channel (4 channels), discard it.
        if image.shape[0] == 4:
            image = image[:3, :, :]
        
        # --- Apply Transforms (if any) ---
        if self.transform:
            image = self.transform(image)
        if self.target_transform:
            label = self.target_transform(label)
            
        return image, label