import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import timm
from tqdm import tqdm

# CONFIGURATION
CHECKPOINT_PATH = os.path.expanduser("~/.cache/unicom/FP16-ViT-B-32.pt") 

class UnicomWrapper(nn.Module):
    def __init__(self, timm_model, projection_weight=None):
        super().__init__()
        self.backbone = timm_model
        # Register buffers on the correct device automatically
        self.register_buffer("mean", torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1))
        self.register_buffer("imagenet_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("imagenet_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        self.proj = None
        if projection_weight is not None:
            out_dim, in_dim = projection_weight.shape
            self.proj = nn.Linear(out_dim, in_dim, bias=False)
            self.proj.weight.data = projection_weight.T 

    def forward(self, x):
        x = x * self.imagenet_std + self.imagenet_mean
        x = (x - self.mean) / self.std
        x = self.backbone.forward_features(x)
        if len(x.shape) == 3: x = x[:, 0]
        elif len(x.shape) == 4: x = F.adaptive_avg_pool2d(x, (1, 1)).flatten(1)
        if self.proj is not None: x = self.proj(x)
        return x

def get_architecture_from_path(path):
    p = path.lower()
    if "vit" in p:
        if "336" in p: return "vit_large_patch14_clip_336"
        if "l-14" in p or "l_14" in p: return "vit_large_patch14_clip_224"
        if "b-32" in p or "b_32" in p: return "vit_base_patch32_clip_224"
        return "vit_base_patch16_clip_224"
    return "resnet50"

def get_unicom_model(device):
    model_name = get_architecture_from_path(CHECKPOINT_PATH)
    print(f"[Kernel] Building {model_name}...")
    backbone = timm.create_model(model_name, pretrained=False, num_classes=0)
    
    if not os.path.exists(CHECKPOINT_PATH):
        raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT_PATH}")

    # Load directly to the GPU if possible
    print(f"[Kernel] Loading weights directly to {device}...")
    ckpt = torch.load(CHECKPOINT_PATH, map_location=device) 
    if "state_dict" in ckpt: ckpt = ckpt["state_dict"]

    timm_dict = {}
    proj_weight = None

    for k, v in ckpt.items():
        k = k.replace("module.", "")
        if "visual.proj" in k or k == "proj":
            proj_weight = v.float()
            continue
        if k.startswith("visual."):
            new_k = k.replace("visual.", "")
            new_k = new_k.replace("class_embedding", "cls_token")
            new_k = new_k.replace("positional_embedding", "pos_embed")
            new_k = new_k.replace("conv1.weight", "patch_embed.proj.weight")
            new_k = new_k.replace("ln_pre.weight", "norm_pre.weight")
            new_k = new_k.replace("ln_pre.bias", "norm_pre.bias")
            new_k = new_k.replace("ln_post.weight", "norm.weight")
            new_k = new_k.replace("ln_post.bias", "norm.bias")
            if "transformer.resblocks" in new_k:
                new_k = new_k.replace("transformer.resblocks", "blocks")
                if "in_proj_" in new_k: new_k = new_k.replace("in_proj_", "qkv.")
                new_k = new_k.replace("mlp.c_fc", "mlp.fc1")
                new_k = new_k.replace("mlp.c_proj", "mlp.fc2")
            timm_dict[new_k] = v

    backbone.load_state_dict(timm_dict, strict=False)
    model = UnicomWrapper(backbone, proj_weight)
    model.eval()
    model.to(device)
    model.float()
    return model

@torch.no_grad()
def compute_features_in_batches(model, X, batch_size, device):
    features_list = []
    total = len(X)
    
    for i in tqdm(range(0, total, batch_size), desc="Extracting Features"):
        batch = X[i : i + batch_size].to(device)
        feats = model(batch)
        feats = F.normalize(feats, p=2, dim=1)
        features_list.append(feats)
        
    return torch.cat(features_list, dim=0)

# === FIX: Added model_arch=None to accept the argument without crashing ===
def compute_full_kernel_gpu(gpu_id, X, batch_size=128, checkpoint_path=None, numclasses=None, model_arch=None):
    """
    Computes the full NxN kernel matrix entirely on GPU.
    Arguments like numclasses and model_arch are ignored by UNICOM but required for API compatibility.
    """
    torch.cuda.set_device(gpu_id)
    device = f"cuda:{gpu_id}"
    
    model = get_unicom_model(device)
    feats = compute_features_in_batches(model, X, batch_size, device)
    
    print(f"[Kernel] Computing dot product matrix ({len(X)}x{len(X)})...")
    K_full = torch.mm(feats, feats.t())
    
    return K_full