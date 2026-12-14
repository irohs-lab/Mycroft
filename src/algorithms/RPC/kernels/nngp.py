import torch
import torch.nn as nn
import os
import gc
from torchvision.models import resnet50, vit_b_16
from tqdm import tqdm

class ResNetFeatureExtractor(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.features = nn.Sequential(*list(model.children())[:-1])
    def forward(self, x):
        x = self.features(x)
        return x.view(x.size(0), -1)

class ViTFeatureExtractor(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        # Replaces the classification head with Identity to extract features
        self.model.heads = nn.Identity()
    def forward(self, x):
        return self.model(x)

def compute_full_kernel_gpu(gpu_id, X, batch_size=128, checkpoint_path=None, numclasses=None, model_arch='resnet50'):
    if numclasses is None: numclasses = 10
    
    torch.cuda.set_device(gpu_id)
    device = f"cuda:{gpu_id}"
    
    # 1. Load Model
    if "resnet" in model_arch:
        model = resnet50(num_classes=numclasses)
    elif "vit" in model_arch:
        model = vit_b_16(num_classes=numclasses)
    else:
        raise ValueError(f"Unknown architecture: {model_arch}")

    if checkpoint_path and os.path.exists(checkpoint_path):
        print(f"[NNGP] Loading checkpoint: {checkpoint_path}")
        ckpt = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(ckpt['state_dict'])
    
    model.eval().to(device)
    
    if "resnet" in model_arch:
        feature_model = ResNetFeatureExtractor(model).to(device)
    else:
        feature_model = ViTFeatureExtractor(model).to(device)
    
    # 2. Extract Features
    features_list = []
    num_samples = len(X)
    
    print(f"[NNGP] Extracting features ({model_arch})...")
    with torch.no_grad():
        for i in tqdm(range(0, num_samples, batch_size), desc="NNGP Feat"):
            batch = X[i : i + batch_size].to(device)
            out = feature_model(batch)
            features_list.append(out)
    
    feats = torch.cat(features_list, dim=0)
    
    # 3. Memory Cleanup (Critical for ViT on 60k images)
    print("[NNGP] Cleaning up model to free VRAM...")
    del model
    del feature_model
    del features_list
    if 'ckpt' in locals(): del ckpt
    gc.collect()
    torch.cuda.empty_cache()
    
    # 4. Compute Kernel
    print("[NNGP] Allocating matrix...")
    try:
        K_full = torch.zeros((num_samples, num_samples), device=device, dtype=torch.float32)
    except torch.cuda.OutOfMemoryError:
        print("Error: OOM allocating 14GB matrix.")
        import sys; sys.exit(1)

    chunk_size = 2000
    
    print("[NNGP] Computing MM in chunks...")
    with torch.no_grad():
        for i in tqdm(range(0, num_samples, chunk_size), desc="MatMul"):
            end = min(i + chunk_size, num_samples)
            res = torch.mm(feats[i:end], feats.t())
            K_full[i:end, :] = res
            del res
            if i % (chunk_size * 5) == 0:
                torch.cuda.empty_cache()
            
    return K_full