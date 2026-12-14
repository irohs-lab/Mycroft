import argparse
import torch
import random
import numpy as np
import os
import pickle as pkl
import pandas as pd
from tqdm import tqdm
from PIL import Image
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
import sys
import hashlib
import yaml
from glob import glob

# --- Argument Parsing ---
parser = argparse.ArgumentParser(description="Optimized RPC with UNICOM/ViT Support")
parser.add_argument('--home_dir', required=True)
parser.add_argument('--mycroft_base_dir', required=True)
parser.add_argument('--root_hash_config', type=str, required=True)
parser.add_argument('--mt_hash_config', type=str, required=True)
parser.add_argument('--do_hash_config', type=str, required=True)
parser.add_argument('--rpc_hash_config', type=str, required=True)
parser.add_argument('--DO_dataset', type=str, required=True)
parser.add_argument('--DO_config', type=str, required=True)
parser.add_argument('--MT_dataset', type=str, required=True)
parser.add_argument('--MT_config', type=str, required=True)
parser.add_argument("--gpu_id", type=str, required=True)
parser.add_argument("--kernel", required=True)
parser.add_argument("--rpc_checkpoint_idx", type=int, default=0)
parser.add_argument("--budget", type=int, default=64)
parser.add_argument("--block_size", type=int, default=128)
parser.add_argument("--dataset_X_path", type=str, required=True)
parser.add_argument("--selection_method", required=True, type=str)
parser.add_argument("--seed", type=int, default=60)
parser.add_argument("--model", required=True, type=str) 
parser.add_argument("--numclasses", type=int, required=True)
parser.add_argument("--num_workers", type=int, default=8, help="CPUs for data loading")

args = parser.parse_args()
os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu_id

# Set Random Seeds
random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)

# --- Imports ---
basepath = os.path.join(args.home_dir, 'training')
sys.path.append(basepath)
from utils import configs

# Directories
root_config_hash = hashlib.md5(args.root_hash_config.encode('UTF-8')).hexdigest()
mt_root_directory = os.path.join(args.mycroft_base_dir, args.root_hash_config + "_" + root_config_hash)
rpc_config_hash = hashlib.md5(args.rpc_hash_config.encode('UTF-8')).hexdigest()
expr_dir = os.path.join(mt_root_directory, "Retrievals", "RPC", f"RPC_{rpc_config_hash}")
os.makedirs(expr_dir, exist_ok=True)

do_config_hash = hashlib.md5(args.do_hash_config.encode('UTF-8')).hexdigest()
do_dir_name = args.do_hash_config.split("_")[0] + "_" + do_config_hash
do_root_directory = os.path.join(mt_root_directory, do_dir_name)
do_ckpt_dir = os.path.join(do_root_directory, "Checkpoints")

# Import Optimized Kernels
import kernels.unicom_kernel as unicom_kernel_new
import kernels.ntk as ntk_opt
import kernels.nngp as nngp_opt
import kernels.laplacel2 as laplace_opt

KERNELS = {
    "unicom": unicom_kernel_new,
    "ntk": ntk_opt,
    "nngp": nngp_opt,
    "laplacel2": laplace_opt
}

# =========================================================
# FAST DATA LOADING
# =========================================================

transform = transforms.Compose([
    transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BILINEAR),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

class RPCImageDataset(Dataset):
    def __init__(self, df, transform=None):
        self.df = df
        self.transform = transform
        self.paths = df['img_path'].values
        if 'label' in df.columns:
            self.labels = df['label'].values
        else:
            self.labels = np.full(len(df), -1)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        path = self.paths[idx]
        label = self.labels[idx]
        try:
            img = Image.open(path).convert("RGB")
            if self.transform:
                img = self.transform(img)
            return img, label
        except Exception as e:
            print(f"Error loading {path}: {e}")
            return torch.zeros(3, 224, 224), -1

def prepare_dataframe(df, base_path, path_column='img_path'):
    if df.empty: return df
    if os.path.isabs(df[path_column].iloc[0]): return df
    df[path_column] = df[path_column].apply(lambda x: os.path.join(base_path, x))
    return df

def load_data_fast(df, batch_size=256, num_workers=8):
    dataset = RPCImageDataset(df, transform=transform)
    loader = DataLoader(
        dataset, 
        batch_size=batch_size, 
        shuffle=False, 
        num_workers=num_workers,
        pin_memory=True 
    )
    img_list = []
    label_list = []
    print(f"Loading {len(df)} images with {num_workers} workers...")
    for imgs, labels in tqdm(loader, desc="Parallel Loading"):
        img_list.append(imgs)
        label_list.append(labels)
    return torch.cat(img_list, dim=0), torch.cat(label_list, dim=0), df

# =========================================================
# RPC LOGIC
# =========================================================

def get_pseudo_labels(K_full, split_index, Z_labels_tensor):
    print("--- Pseudo-Labeling ---")
    K_XZ = K_full[:split_index, split_index:]
    best_match_values, best_match_indices = torch.max(K_XZ, dim=1)
    
    if not isinstance(Z_labels_tensor, torch.Tensor):
        Z_labels_tensor = torch.tensor(Z_labels_tensor)
    Z_labels_tensor = Z_labels_tensor.to(best_match_indices.device)
    
    pseudo_labels = Z_labels_tensor[best_match_indices]
    print(f"Inferred {len(pseudo_labels)} labels.")
    return pseudo_labels.cpu().numpy()

def rpc_selection_greedy(K_full, T, split_index):
    n = split_index
    F = torch.zeros((K_full.shape[0], T), device=K_full.device)
    probs = torch.diag(K_full[:n, :n]).clone()
    S = []
    for i in range(T):
        if probs.sum() < 1e-8: break
        s = torch.argmax(probs).item()
        S.append(s)
        A_s = K_full[:, s] - F[:, :i] @ F[s, :i]
        if A_s[s].abs() >= 1e-6:
            F[:, i] = A_s / A_s[s].sqrt()
        probs -= F[:n, i] ** 2
        probs.clamp_(min=0)
    return S

def rpc_selection_random(K_full, T, split_index, seed=None):
    if seed: torch.manual_seed(seed)
    n = split_index
    F = torch.zeros((K_full.shape[0], T), device=K_full.device)
    probs = torch.diag(K_full[:n, :n]).clone()
    S = []
    for i in range(T):
        total_prob = probs.sum()
        if total_prob < 1e-8: break
        s = torch.multinomial(probs / total_prob, 1).item()
        S.append(s)
        A_s = K_full[:, s] - F[:, :i] @ F[s, :i]
        if A_s[s].abs() < 1e-6: continue
        F[:, i] = A_s / A_s[s].sqrt()
        probs -= F[:n, i] ** 2
        probs.clamp_(min=0)
    return S

def select_support_gain_based(K_full, split_index, k_support=10, greedy=False, seed=42):
    torch.manual_seed(seed)
    n = split_index
    K_XX = K_full[:n, :n]
    K_ZX = K_full[n:, :n]
    device = K_XX.device
    m = K_ZX.shape[0]
    selected = []
    
    K_ZS = torch.empty((m, 0), dtype=torch.float32, device=device)
    KSS_inv = None
    mask = torch.ones(n, dtype=torch.bool, device=device)

    for _ in range(k_support):
        idx_available = mask.nonzero(as_tuple=True)[0]
        
        # Safety check: if no candidates left, stop early
        if len(idx_available) == 0:
            break
            
        k_zs_all = K_ZX[:, idx_available]
        k_ss_diag = K_XX[idx_available, idx_available]

        if len(selected) == 0:
            numer = (k_zs_all ** 2).sum(dim=0)
            denom = k_ss_diag
        else:
            k_s_all = K_XX[selected][:, idx_available]
            proj = K_ZS @ (KSS_inv @ k_s_all)
            residual = k_zs_all - proj
            numer = (residual ** 2).sum(dim=0)
            denom = k_ss_diag - (k_s_all.T @ KSS_inv @ k_s_all).diag()

        gain = numer / denom.clamp(min=1e-8)
        
        if not greedy:
            probs = gain / gain.sum()
            pick_idx = torch.multinomial(probs.float(), 1).item()
        else:
            pick_idx = gain.argmax().item()

        s = idx_available[pick_idx].item()
        selected.append(s)
        mask[s] = False 
        
        new_col = K_ZX[:, s].unsqueeze(1)
        K_ZS = torch.cat([K_ZS, new_col], dim=1)

        if len(selected) == 1:
            val = K_XX[s, s].item()
            KSS_inv = torch.tensor([[1.0 / (val + 1e-6)]], dtype=torch.float32, device=device)
        else:
            KSS = K_XX[selected][:, selected]
            KSS_inv = torch.linalg.pinv(KSS, rcond=1e-5)

    return selected

# =========================================================
# MAIN EXECUTION
# =========================================================
def main():
    print("--- Loading Data (Fast) ---")
    do_base = configs.dataset_root_paths[args.DO_dataset]
    df_X = prepare_dataframe(pd.read_pickle(args.dataset_X_path), do_base)
    X_data, _, X_df = load_data_fast(df_X, batch_size=args.block_size, num_workers=args.num_workers)
    
    mt_base = configs.dataset_root_paths[args.MT_dataset]
    mt_hash_config_hash = hashlib.md5(args.mt_hash_config.encode('UTF-8')).hexdigest()
    val_conf = configs.dataset_configs[args.MT_dataset]['val'][args.MT_config]
    dhard_path = os.path.join(mt_root_directory, "Datasets", val_conf.replace(".pkl", f"_val_sub_empirical_{mt_hash_config_hash}.pkl"))
    
    if not os.path.exists(dhard_path):
        raise FileNotFoundError(f"D_hard file not found at: {dhard_path}")

    df_Z = prepare_dataframe(pd.read_pickle(dhard_path), mt_base)
    Z_data, Z_labels_tensor, _ = load_data_fast(df_Z, batch_size=args.block_size, num_workers=args.num_workers)

    X_cat = torch.cat([X_data, Z_data], dim=0)
    split_index = len(X_data)

    # --- Checkpoints ---
    checkpoint_path = "DUMMY_PATH"
    if args.kernel == "unicom":
        print(f"[INFO] Kernel is UNICOM. Skipping DO checkpoint search.")
    else:
        print(f"Searching for checkpoints in: {do_ckpt_dir}")
        def extract_epoch(ckpt_path):
            return int(os.path.basename(ckpt_path).split("_")[0])
        all_ckpts = sorted(glob(os.path.join(do_ckpt_dir, "*_checkpoint.pth.tar")), key=extract_epoch)
        if not all_ckpts: raise FileNotFoundError(f"No checkpoints found in {do_ckpt_dir}")
        checkpoint_path = all_ckpts[args.rpc_checkpoint_idx]

    # --- Compute Kernel ---
    print(f"Computing Kernel ({args.kernel}) on GPU using model {args.model}...")
    kernel_mod = KERNELS[args.kernel]
    
    K_full = kernel_mod.compute_full_kernel_gpu(
        gpu_id=0, 
        X=X_cat, 
        batch_size=args.block_size,
        checkpoint_path=checkpoint_path,
        numclasses=args.numclasses,
        model_arch=args.model
    )
    
    print(f"Kernel Computed. Shape: {K_full.shape}")

    # --- Pseudo Labeling ---
    pseudo_labels_X = get_pseudo_labels(K_full, split_index, Z_labels_tensor)
    X_df['label'] = pseudo_labels_X
    
    # DEBUG: Print distribution
    print("\nPseudo-Label Distribution in DO:")
    print(X_df['label'].value_counts())

    # --- Selection ---
    print("\n--- Running Selection ---")
    unique_classes = sorted(X_df['label'].unique())
    num_classes = len(unique_classes)
    
    if num_classes == 0:
        print("Error: No classes found.")
        return

    budget_per_class = args.budget // num_classes
    remainder = args.budget % num_classes
    print(f"Classes: {num_classes}, Target Budget Per Class: {budget_per_class}")
    
    all_selected = []

    for class_id in tqdm(unique_classes):
        indices_X = np.where(X_df['label'].values == class_id)[0]
        
        # === FIX: Handle empty/small classes ===
        available_count = len(indices_X)
        if available_count == 0:
            print(f"[Warn] Class {class_id} has 0 samples. Skipping.")
            continue
            
        curr_budget = budget_per_class + (1 if class_id < remainder else 0)
        
        if curr_budget > available_count:
            print(f"[Warn] Class {class_id}: Requested {curr_budget}, but only {available_count} available. Taking all.")
            curr_budget = available_count
        # =======================================
        
        indices_X_torch = torch.tensor(indices_X, device=K_full.device)
        
        if "global" in args.selection_method:
            K_sub = K_full.index_select(0, indices_X_torch).index_select(1, indices_X_torch)
            sub_split = len(indices_X)
            
            if args.selection_method == "global-greedy":
                local_sel = rpc_selection_greedy(K_sub, curr_budget, sub_split)
            else:
                local_sel = rpc_selection_random(K_sub, curr_budget, sub_split, seed=args.seed)
                
        elif "local" in args.selection_method:
            z_indices = np.where(Z_labels_tensor.numpy() == class_id)[0]
            if len(z_indices) == 0:
                # Fallback to global
                K_sub = K_full.index_select(0, indices_X_torch).index_select(1, indices_X_torch)
                sub_split = len(indices_X)
                
                # We reuse the logic below to keep it clean
                sel_func = rpc_selection_greedy if "greedy" in args.selection_method else rpc_selection_random
                local_sel = sel_func(K_sub, curr_budget, sub_split)
            else:
                indices_Z_torch = torch.tensor(z_indices + split_index, device=K_full.device)
                combined_indices = torch.cat([indices_X_torch, indices_Z_torch])
                K_sub = K_full.index_select(0, combined_indices).index_select(1, combined_indices)
                sub_split = len(indices_X)
                
                if args.selection_method == "local-greedy":
                    local_sel = select_support_gain_based(K_sub, sub_split, curr_budget, greedy=True)
                else:
                    local_sel = select_support_gain_based(K_sub, sub_split, curr_budget, greedy=False)

        all_selected.extend(indices_X[local_sel])

    all_selected = np.array(all_selected)
    selected_df = X_df.iloc[all_selected].reset_index(drop=True)
    print(f"\nSelected {len(selected_df)} samples.")
    print("Selection Distribution:")
    print(selected_df['label'].value_counts())
    
    out_path = os.path.join(expr_dir, "retrieved_rpc_greedy.pkl")
    with open(out_path, "wb") as f: pkl.dump(selected_df, f)
    print(f"Saved to {out_path}")

if __name__ == "__main__":
    main()