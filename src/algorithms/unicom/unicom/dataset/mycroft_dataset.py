
import pandas as pd
from torch.utils.data import Dataset
import PIL.Image
import torch

class mycroft_dataset(Dataset):
    def __init__(self, dataframe, transform=None):
        """
        Updated constructor to accept a DataFrame directly.
        This aligns it with the new pipeline where the main script handles data loading.
        """
        self.df = dataframe.copy()
        self.transform = transform

        # CRITICAL FIX: The training process requires integer class labels, not strings.
        # This converts string labels (e.g., 'dog') into integer IDs (e.g., 0).
        self.classes = sorted(self.df['label'].unique())
        self.class_to_idx = {class_name: i for i, class_name in enumerate(self.classes)}
        self.df['label_idx'] = self.df['label'].map(self.class_to_idx)
    
    def __len__(self):
        return len(self.df)

    def nb_classes(self):
        return len(self.classes)

    def __getitem__(self, idx):
        img_path = self.df.iloc[idx]['img_path']
        # Use the integer label index for the model
        label = self.df.iloc[idx]['label_idx']

        try:
            im = PIL.Image.open(img_path)
            # Ensure image is in RGB format
            if im.mode != 'RGB':
                im = im.convert('RGB')
        except Exception as e:
            print(f"ERROR: Could not load image {img_path}. Details: {e}")
            # Return a placeholder tensor to avoid crashing the whole batch
            return torch.zeros(3, 224, 224), -1 

        if self.transform is not None:
            im = self.transform(im)
            
        return im, label

    def get_label(self, idx):
        """Returns the original string label if needed elsewhere."""
        return self.df.iloc[idx]['label']