import os
import pandas as pd
from sklearn.model_selection import train_test_split
import numpy as np

def create_datasets():
    food101_dir = "<your-path>/datasets/food-101/images"
    upmc_train_dir = "<your-path>/datasets/UPMC-food-101/images/train"
    upmc_test_dir = "<your-path>/datasets/UPMC-food-101/images/test"
    
    out_dir = "<your-path>/Mycroft-Data-Sharing/datasets"
    os.makedirs(out_dir, exist_ok=True)
    
    classes = sorted(os.listdir(food101_dir))
    class_to_label = {cls: i for i, cls in enumerate(classes)}
    
    thrashed_classes = [
        'french_onion_soup', 'hot_and_sour_soup', 'pho', 'takoyaki',
        'churros', 'beignets', 'lobster_bisque', 'sashimi',
        'clam_chowder', 'onion_rings'
    ]
    
    # -----------------------------
    # MT Dataset (Food-101)
    # -----------------------------
    mt_train_data = []
    mt_val_data = []
    
    for cls in classes:
        cls_dir = os.path.join(food101_dir, cls)
        if not os.path.isdir(cls_dir):
            continue
        
        images = [os.path.join("food-101/images", cls, img) for img in os.listdir(cls_dir) if img.endswith('.jpg')]
        label = class_to_label[cls]
        
        # 80/20 split
        train_imgs, val_imgs = train_test_split(images, test_size=0.2, random_state=42)
        
        # Severely reduce train samples for thrashed classes
        if cls in thrashed_classes:
            train_imgs = train_imgs[:30] # severely reduce to 30 samples
            
        for img in train_imgs:
            mt_train_data.append({'img_path': img, 'label': label, 'class': cls})
        for img in val_imgs:
            mt_val_data.append({'img_path': img, 'label': label, 'class': cls})
            
    df_mt_train = pd.DataFrame(mt_train_data)
    df_mt_val = pd.DataFrame(mt_val_data)
    
    df_mt_train.to_pickle(os.path.join(out_dir, "MT_food101_train.pkl"))
    df_mt_val.to_pickle(os.path.join(out_dir, "MT_food101_val.pkl"))
    print(f"Saved MT_food101_train.pkl with {len(df_mt_train)} samples")
    print(f"Saved MT_food101_val.pkl with {len(df_mt_val)} samples")

    # -----------------------------
    # DO Dataset (UPMC-Food-101)
    # -----------------------------
    do_train_data = []
    do_val_data = []
    
    for cls in classes:
        train_cls_dir = os.path.join(upmc_train_dir, cls)
        test_cls_dir = os.path.join(upmc_test_dir, cls)
        
        label = class_to_label[cls]
        
        if os.path.isdir(train_cls_dir):
            train_imgs = [os.path.join("UPMC-food-101/images/train", cls, img) for img in os.listdir(train_cls_dir) if img.endswith('.jpg')]
            for img in train_imgs:
                do_train_data.append({'img_path': img, 'label': label, 'class': cls})
                
        if os.path.isdir(test_cls_dir):
            test_imgs = [os.path.join("UPMC-food-101/images/test", cls, img) for img in os.listdir(test_cls_dir) if img.endswith('.jpg')]
            for img in test_imgs:
                do_val_data.append({'img_path': img, 'label': label, 'class': cls})
                
    df_do_train = pd.DataFrame(do_train_data)
    df_do_val = pd.DataFrame(do_val_data)
    
    df_do_train.to_pickle(os.path.join(out_dir, "DO_food101_train.pkl"))
    df_do_val.to_pickle(os.path.join(out_dir, "DO_food101_val.pkl"))
    print(f"Saved DO_food101_train.pkl with {len(df_do_train)} samples")
    print(f"Saved DO_food101_val.pkl with {len(df_do_val)} samples")

if __name__ == "__main__":
    create_datasets()
