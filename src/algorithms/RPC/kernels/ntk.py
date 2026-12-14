import torch
import numpy as np
import os
import gc
from torchvision.models import resnet50, vit_b_16
from torch.func import functional_call, vmap, jacrev
from tqdm import tqdm

# =========================================================
# 1. PARAMETER EXTRACTION (Strictly HEAD ONLY)
# =========================================================
def extract_head_params(model, numclasses, model_arch):
    """
    Extracts ONLY the classification head parameters.
    This reduces parameter count from ~25M to ~10k, making NTK instant.
    """
    params = {}
    static_keys = []
    
    if "resnet" in model_arch:
        for name, p in model.named_parameters():
            # ONLY extract fc.weight and fc.bias
            if name == "fc.weight":
                params[name] = p[:numclasses]
            elif name == "fc.bias":
                params[name] = p[:numclasses]
            else:
                static_keys.append(name)

    elif "vit" in model_arch:
        for name, p in model.named_parameters():
            # ONLY extract heads.head
            if name == "heads.head.weight":
                params[name] = p[:numclasses]
            elif name == "heads.head.bias":
                params[name] = p[:numclasses]
            else:
                static_keys.append(name)
                
    return params, static_keys

# =========================================================
# 2. VECTORIZED GRADIENT COMPUTATION
# =========================================================
def get_gradients_vectorized(model, params, static_params, inputs, numclasses, model_arch):
    
    def fmodel(p, x):
        # We assume the body is static. We only swap the head params.
        # However, functional_call expects a full state dict usually.
        # To make this fast and simple, we run the body NORMALLY (no grads),
        # and then run the head MANUALLY using 'p'.
        
        x = x.unsqueeze(0)
        
        if "resnet" in model_arch:
            # 1. Run Static Body
            with torch.no_grad():
                x = model.conv1(x); x = model.bn1(x); x = model.relu(x); x = model.maxpool(x)
                x = model.layer1(x); x = model.layer2(x); x = model.layer3(x); x = model.layer4(x)
                x = model.avgpool(x)
                feat = torch.flatten(x, 1)
            
            # 2. Run Active Head (Track Grads)
            logits = torch.nn.functional.linear(feat, p["fc.weight"], p["fc.bias"])
            
        elif "vit" in model_arch:
            # 1. Run Static Body
            with torch.no_grad():
                x = model._process_input(x)
                n = x.shape[0]
                batch_class_token = model.class_token.expand(n, -1, -1)
                x = torch.cat([batch_class_token, x], dim=1)
                x = model.encoder(x)
                feat = x[:, 0]
            
            # 2. Run Active Head (Track Grads)
            logits = torch.nn.functional.linear(feat, p["heads.head.weight"], p["heads.head.bias"])

        return logits.squeeze(0)

    # Compute Jacobian efficiently
    J = vmap(jacrev(fmodel, argnums=0), (None, 0))(params, inputs)
    
    grads_flat = []
    for k, v in J.items():
        grads_flat.append(v.flatten(start_dim=1))
        
    return torch.cat(grads_flat, dim=1)

# =========================================================
# 3. MAIN COMPUTATION
# =========================================================
def compute_full_kernel_gpu(gpu_id, X, batch_size=None, checkpoint_path=None, numclasses=None, model_arch='resnet50'):
    if numclasses is None: numclasses = 10
    
    # We can use larger batches now because params are tiny
    grad_batch_size = 128 
    row_block_size = 512 
    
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
        print(f"[NTK] Loading checkpoint: {checkpoint_path}")
        ckpt = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(ckpt['state_dict'])
    
    model.eval().to(device)
    
    # 2. Extract Head Params
    active_params, _ = extract_head_params(model, numclasses, model_arch)
    
    # We don't need static_params dict because we use the model instance for the body
    static_params = {} 
    
    # Move active params to tensors
    active_params = {k: v.clone().detach().requires_grad_().to(device) for k, v in active_params.items()}
    
    num_active = sum(p.numel() for p in active_params.values())
    print(f"[NTK] FAST MODE: Computing gradients for {num_active} parameters (Head Only).")

    # 3. Allocate Matrix (Hybrid to be safe, or GPU if fits)
    N = len(X)
    print(f"[NTK] Allocating {N}x{N} matrix...")
    try:
        K_full = torch.zeros((N, N), device=device, dtype=torch.float32)
        on_gpu = True
    except:
        print("[NTK] GPU OOM for Matrix. Switching to CPU storage.")
        K_full = torch.zeros((N, N), dtype=torch.float32)
        on_gpu = False

    # 4. Compute
    print("[NTK] Starting computation loop...")
    
    for i in tqdm(range(0, N, row_block_size), desc="NTK Rows"):
        
        # A. Compute Gradients for Row Block
        X_row_block = X[i : i + row_block_size]
        grads_row = []
        
        for k in range(0, len(X_row_block), grad_batch_size):
            batch = X_row_block[k : k + grad_batch_size].to(device)
            # vmap handles grads
            g = get_gradients_vectorized(model, active_params, static_params, batch, numclasses, model_arch)
            grads_row.append(g)
            
        grads_row = torch.cat(grads_row, dim=0) # [RowBlock, GradDim]
        
        # B. Inner Loop
        for j in range(0, N, row_block_size):
            if j < i: continue 
            
            if i == j:
                grads_col = grads_row
            else:
                X_col_block = X[j : j + row_block_size]
                grads_col_list = []
                for k in range(0, len(X_col_block), grad_batch_size):
                    batch = X_col_block[k : k + grad_batch_size].to(device)
                    g = get_gradients_vectorized(model, active_params, static_params, batch, numclasses, model_arch)
                    grads_col_list.append(g)
                grads_col = torch.cat(grads_col_list, dim=0)

            # C. Dot Product
            block = torch.mm(grads_row, grads_col.t())
            
            # D. Store
            if not on_gpu: block = block.cpu()
            
            r_start, r_end = i, i + block.shape[0]
            c_start, c_end = j, j + block.shape[1]
            
            K_full[r_start:r_end, c_start:c_end] = block
            
            if i != j:
                K_full[c_start:c_end, r_start:r_end] = block.t()
            
            if i != j: del grads_col
            
        del grads_row
        # Less frequent cleanup needed now
        if i % (row_block_size * 5) == 0:
            torch.cuda.empty_cache()

    return K_full if K_full.device.type == 'cuda' else K_full.to(device)

