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
        self.model.heads = nn.Identity()
    def forward(self, x):
        return self.model(x)

def compute_full_kernel_gpu(gpu_id, X, batch_size=128, checkpoint_path=None, numclasses=None, model_arch='resnet50', sigma=1.0, eps=1e-8):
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
        print(f"[Laplace] Loading checkpoint: {checkpoint_path}")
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
    
    print(f"[Laplace] Extracting features ({model_arch})...")
    with torch.no_grad():
        for i in tqdm(range(0, num_samples, batch_size), desc="Laplace Feat"):
            batch = X[i : i + batch_size].to(device)
            out = feature_model(batch)
            features_list.append(out)
            
    feats = torch.cat(features_list, dim=0)
    
    # 3. Cleanup
    print("[Laplace] Cleaning up model to free VRAM...")
    del feature_model
    del model
    del features_list
    gc.collect()
    torch.cuda.empty_cache()
    
    # 4. Compute Metrics
    print("[Laplace] Computing Norms...")
    norms = feats.norm(dim=1)
    feats_n = feats / (norms[:, None] + eps)
    
    print("[Laplace] Allocating matrix...")
    try:
        K_full = torch.zeros((num_samples, num_samples), device=device, dtype=torch.float32)
    except torch.cuda.OutOfMemoryError:
        print("Error: OOM. The matrix is too large for this GPU.")
        import sys; sys.exit(1)

    chunk_size = 1000 
    
    print("[Laplace] Computing Kernel in chunks...")
    with torch.no_grad():
        for i in tqdm(range(0, num_samples, chunk_size), desc="Kernel Chunks"):
            end = min(i + chunk_size, num_samples)
            feat_chunk = feats_n[i:end] 
            norm_chunk = norms[i:end]
            
            dists = torch.cdist(feat_chunk, feats_n, p=2)
            K_chunk = torch.exp(-dists / sigma)
            K_chunk = K_chunk * (norm_chunk[:, None] * norms[None, :])
            
            K_full[i:end, :] = K_chunk
            del dists, K_chunk
            if i % (chunk_size * 5) == 0:
                torch.cuda.empty_cache()
    
    return K_full