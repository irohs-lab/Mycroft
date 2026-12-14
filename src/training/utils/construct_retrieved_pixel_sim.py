import os
import argparse
import hashlib
import configs
import pandas as pd
import numpy as np
import yaml
import torch
from torchvision import transforms
from torch.utils.data import DataLoader, Dataset
import PIL.Image

class SimpleImageDataset(Dataset):
    def __init__(self, df, transform, base_dir=None):
        self.df = df.copy()
        self.transform = transform
        self.base_dir = base_dir

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        img_path = self.df.iloc[idx]['img_path']
        if self.base_dir and not img_path.startswith('/'):
            img_path = os.path.join(self.base_dir, img_path)
            
        try:
            im = PIL.Image.open(img_path).convert('RGB')
        except Exception as e:
            im = PIL.Image.new('RGB', (224, 224))
            
        if self.transform is not None:
            im = self.transform(im)
        return im, self.df.iloc[idx]['class'], img_path

def get_pixel_features(dataloader):
    features = []
    classes = []
    for imgs, cls, _ in dataloader:
        # imgs shape: [B, 3, 224, 224]
        # Flatten to: [B, 3 * 224 * 224]
        feats = imgs.view(imgs.size(0), -1)
        features.append(feats)
        classes.extend(cls)
    if not features:
        return torch.tensor([]), []
    return torch.cat(features, dim=0), classes

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Constructing Pixel-level Similarity-based Dhard')
    parser.add_argument('--mycroft_base_dir', type=str)
    parser.add_argument('--root_hash_config', type=str)
    parser.add_argument('--do_hash_config', type=str)
    parser.add_argument('--mt_hash_config', type=str)
    parser.add_argument('--construct_hash_config', type=str)
    parser.add_argument('--MT_dataset', type=str)
    parser.add_argument('--MT_config', type=str)
    parser.add_argument('--DO_dataset', type=str)
    parser.add_argument('--DO_config', type=str)
    parser.add_argument("--num_candidates", type=int)
    parser.add_argument('--per_class_budget', type=int)
    parser.add_argument('--arch', type=str, default='resnet50')
    parser.add_argument('--top_k', type=int, default=200, help="Number of retrieved neighbors per query")
    parser.add_argument('--seed', default=42, type=int)
    args = parser.parse_args()

    root_config = args.root_hash_config
    root_config_hash = hashlib.md5(root_config.encode('UTF-8')).hexdigest()
    mt_config_str = root_config + "_" + root_config_hash
    mt_root_directory = os.path.join(args.mycroft_base_dir, mt_config_str)

    do_config_hash = hashlib.md5(args.do_hash_config.encode('UTF-8')).hexdigest()
    sim_config_hash = hashlib.md5(args.construct_hash_config.encode('UTF-8')).hexdigest()
    expr_name = f"Similarity_{sim_config_hash}_{do_config_hash}"

    sim_retrievals_folder = "Retrievals/Similarity/"
    expr_path = os.path.join(mt_root_directory, sim_retrievals_folder)
    expr_dir = os.path.join(expr_path, expr_name)
    os.makedirs(expr_dir, exist_ok=True)

    # Save Config yaml
    all_args = args._get_kwargs()
    expr_config_dict = {tup[0]:tup[1] for tup in all_args}
    yaml_file = os.path.join(expr_dir, "Config.yaml")
    with open(yaml_file, 'w') as yaml_out:
        yaml.dump(expr_config_dict, yaml_out)

    # Output file
    dataset_name = f"df_{args.DO_dataset}_{args.DO_config}_{sim_config_hash}_{sim_config_hash}_{do_config_hash}.pkl"
    output_pkl = os.path.join(mt_root_directory, "Similarity", dataset_name)
    retrievals_pkl = os.path.join(expr_dir, dataset_name)
    os.makedirs(os.path.join(mt_root_directory, "Similarity"), exist_ok=True)

    # Preprocessing transforms (Standard resize/crop/normalize to match other baselines)
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        normalize,
    ])

    # Load DO dataset
    do_dataset_base_path = configs.dataset_root_paths[args.DO_dataset]
    do_train_config = configs.dataset_configs[args.DO_dataset]['train'][args.DO_config]
    do_train_path = os.path.join(do_dataset_base_path, do_train_config)
    df_do = pd.read_pickle(do_train_path)

    # Load D_hard
    mt_hash = hashlib.md5(args.mt_hash_config.encode('UTF-8')).hexdigest()
    datasets_dir = os.path.join(mt_root_directory, "Datasets")
    val_config = configs.dataset_configs[args.MT_dataset]['val'][args.MT_config]
    dhard_sub_config = val_config.replace(".pkl", f"_val_sub_empirical_{mt_hash}.pkl")
    dhard_path = os.path.join(datasets_dir, dhard_sub_config)
    print(f"Loading D_hard from {dhard_path}")
    df_mt = pd.read_pickle(dhard_path)
    mt_dataset_base_path = configs.dataset_root_paths[args.MT_dataset]

    target_classes = sorted(df_mt['class'].unique())
    print(f"Target classes found in D_hard: {target_classes}")

    final_indices = []
    
    for cls in target_classes:
        print(f"Processing class: {cls}")
        df_do_cls = df_do[df_do['class'] == cls]
        df_mt_cls = df_mt[df_mt['class'] == cls]
        
        if df_do_cls.empty or df_mt_cls.empty:
            print(f"Skipping {cls} (empty DO or MT subset)")
            continue
            
        do_loader = DataLoader(SimpleImageDataset(df_do_cls, transform, do_dataset_base_path), batch_size=128, shuffle=False, num_workers=4)
        mt_loader = DataLoader(SimpleImageDataset(df_mt_cls, transform, mt_dataset_base_path), batch_size=128, shuffle=False, num_workers=4)
        
        do_feats, _ = get_pixel_features(do_loader)
        mt_feats, _ = get_pixel_features(mt_loader)
        
        do_feats = torch.nn.functional.normalize(do_feats, p=2, dim=1)
        mt_feats = torch.nn.functional.normalize(mt_feats, p=2, dim=1)
        
        # sim_matrix: [num_do, num_mt]
        sim_matrix = torch.mm(do_feats, mt_feats.transpose(0, 1))
        
        # Unicom-style Top-k-veto voting:
        # 1. For each query, find the top_k closest DO candidates
        top_k_ret = min(args.top_k, len(df_do_cls))
        _, topk_indices_per_query = torch.topk(sim_matrix, k=top_k_ret, dim=0) # shape: [top_k_ret, num_queries]
        
        # 2. Count occurrences (votes) of each candidate
        candidate_counts = {}
        indices_np = topk_indices_per_query.numpy()
        for col in range(indices_np.shape[1]):
            for idx in indices_np[:, col]:
                candidate_counts[idx] = candidate_counts.get(idx, 0) + 1
                
        # 3. Sort candidates by vote count in descending order
        sorted_candidates = sorted(candidate_counts.items(), key=lambda item: item[1], reverse=True)
        
        # Select top candidates up to per_class_budget
        budget = min(args.per_class_budget, len(df_do_cls))
        selected_candidates = [c[0] for c in sorted_candidates[:budget]]
        
        # If unique retrieved candidates are fewer than budget, fill the rest with remaining candidates
        if len(selected_candidates) < budget:
            all_indices = set(range(len(df_do_cls)))
            remaining = list(all_indices - set(selected_candidates))
            selected_candidates.extend(remaining[:budget - len(selected_candidates)])
            
        global_indices = df_do_cls.iloc[selected_candidates].index.tolist()
        final_indices.extend(global_indices)

    df_useful = df_do.loc[final_indices]
    df_useful.to_pickle(output_pkl)
    df_useful.to_pickle(retrievals_pkl)
    print(f"Retrieved {len(df_useful)} samples successfully. Saved to {output_pkl} and {retrievals_pkl}")
