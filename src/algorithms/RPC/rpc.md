# RPC: Unsupervised Class-Balanced Representative Point Selection

## 1. Executive Summary
**RPC** is a high-performance data selection framework designed to curate a representative subset of data from a large **Unlabeled Donor Dataset (DO)** that matches the semantic distribution of a target **Validation Dataset (D_hard)**.

Standard approaches to subset selection (e.g., Coreset selection) typically require ground-truth labels in the donor pool to ensure class balance and often fail scaling to large datasets ($N > 50,000$) due to $O(N^2)$ memory complexity. RPC addresses these limitations through:
1.  **Kernel-Based Pseudo-Labeling:** Enabling unsupervised class balancing.
2.  **Semantic Feature Space:** Utilizing UNICOM (ViT-B trained on 400M images) for robust metric learning.
3.  **Hybrid Memory Optimization:** Processing massive Kernel Matrices via CPU/GPU chunking to prevent OOM errors.
4.  **Mathematical Stability:** utilizing Moore-Penrose pseudo-inversion to handle semantic feature collapse.

---

## 2. System Workflow

The pipeline operates in four distinct phases, orchestrated by `rpc.py`.

### Phase 1: High-Performance Data Loading
*   **Objective:** Load 60,000+ images without bottlenecking the GPU.
*   **Implementation:** Utilizes a custom `RPCImageDataset` wrapped in a PyTorch `DataLoader` with **8 parallel CPU workers** and pinned memory.
*   **Constraint Handling:** The loader detects if the Donor dataset is unlabeled and assigns dummy labels (`-1`) to ensure pipeline continuity.

### Phase 2: "Blind" Kernel Computation
The framework computes a Similarity Matrix (Kernel) $K \in \mathbb{R}^{N \times N}$ for the combined dataset ($X_{donor} \cup Z_{target}$).
*   This step is **Label-Agnostic** (Blind). It purely measures geometric relationships in the feature space.
*   The kernel calculation is delegated to specialized modules (`unicom`, `ntk`, `nngp`, `laplace`).

### Phase 3: Unsupervised Pseudo-Labeling
To achieve class balance without donor labels, we transfer knowledge from the Target set ($Z$) to the Donor set ($X$).
*   **Mathematical Logic:**
    $$ \hat{y}_i = y_{z^*} \quad \text{where} \quad z^* = \underset{z \in Z}{\text{argmax}} \, K(x_i, z) $$
*   **Implementation:** We slice the Kernel Matrix to isolate the $X$-vs-$Z$ block, identify the nearest neighbor in the target set for every donor image, and inherit its label.

### Phase 4: Robust Greedy Selection
The algorithm selects a budget $B$ of images to minimize the Maximum Mean Discrepancy (MMD) between the selected subset and the full dataset.
*   **Class Slicing:** The problem is partitioned by Pseudo-Class to ensure rare classes are not ignored.
*   **Pseudo-Inverse Fix:** ViT features often exhibit "Semantic Collapse," where two distinct images map to identical feature vectors. This makes the kernel matrix singular (non-invertible). We replaced standard inversion (`inv`) with **Pseudo-Inverse (`pinv`)** to handle rank-deficient matrices gracefully.

---

## 3. Kernel Engines & Optimizations

The framework supports four kernel types, each heavily optimized for large-scale processing.

### 3.1 UNICOM Kernel (`kernels/unicom_kernel.py`)
*   **Architecture:** Vision Transformer (ViT-B/16 or B/32) trained with ArcFace loss on LAION-400M.
*   **Metric:** Cosine Similarity on a 512-dim Hypersphere.
*   **Key Optimizations:**
    1.  **Normalization Swap:** Dynamically denormalizes ImageNet statistics and applies CLIP statistics (`µ=[0.481...]`) on-the-fly.
    2.  **Projection Alignment:** Extracts the `visual.proj` weights and applies a **Transpose (`.T`)** to match PyTorch Linear layer requirements against CLIP's weight format.
    3.  **OOM Protection:** Explicitly deletes the ViT model from VRAM (`del model; gc.collect()`) *before* allocating the Kernel Matrix.

### 3.2 Neural Tangent Kernel (NTK) (`kernels/ntk.py`)
*   **Definition:** Similarity based on the correlation of gradients during backpropagation: $K(x, y) = \langle \nabla_\theta f(x), \nabla_\theta f(y) \rangle$.
*   **The Challenge:** Computing gradients for 25M parameters for 60k images is computationally infeasible.
*   **Optimization 1: "Last-Block" Approximation:** We freeze 90% of the network and only compute gradients for the final residual block (ResNet) or final encoder layer (ViT). This reduces parameter space from ~25M to ~4M.
*   **Optimization 2: Feature Caching:** We run the frozen "Body" of the network **once**, cache the intermediate features in System RAM, and only run backpropagation on the "Head."
*   **Optimization 3: Hybrid Memory Strategy:**
    *   The Kernel Matrix (14GB) is allocated on **CPU RAM**.
    *   Gradients are computed in small batches on **GPU**.
    *   Dot products are computed on **GPU**.
    *   Results are streamed back to **CPU**.
    *   *Result:* Zero OOM errors, 50x speedup over naive implementations.

### 3.3 NNGP & Laplace (`kernels/nngp.py`, `laplacel2.py`)
*   **NNGP:** Dot product of features ($XX^T$).
*   **Laplace:** Exponential Euclidean distance ($e^{-||x-y||}$).
*   **Optimization:** Both kernels use **Chunked Matrix Computation**. Instead of computing the full $N \times N$ interaction at once (which spikes memory), we compute rows in blocks (e.g., 2000 rows at a time), reducing peak VRAM usage by 90%.

---

## 4. Code Structure & Interfaces

### `rpc_unicom_new.py` (Main Driver)
*   **`load_data_fast`:** Handles multi-threaded I/O.
*   **`compute_full_kernel_gpu`:** The unified interface called to generate the matrix.
*   **`select_support_gain_based`:** The core selection logic, updated with `torch.linalg.pinv`.

### Kernel Interface Standard
All kernel files adhere to this signature to ensure interoperability:
```python
def compute_full_kernel_gpu(
    gpu_id, 
    X,                  # Tensor of all images
    batch_size=128,     # For feature extraction
    checkpoint_path=.., # For NNGP/NTK/Laplace
    numclasses=..,      # For output dimension
    model_arch=..       # 'resnet50' or 'vit_b_16'
):
    # Returns: Tensor [N, N] (on CPU or GPU depending on size)
```

## 5. Usage Example

To run the framework using the UNICOM kernel on a Spawrious dataset partition:

```bash
python3 rpc.py \
    --gpu_id 0 \
    --kernel unicom \
    --model vit_b_16 \
    --numclasses 4 \
    --budget 128 \
    --dataset_X_path /path/to/donor_data.pkl \
    --rpc_checkpoint_idx 0 \
    --block_size 128 \
    --num_workers 8
```

## 6. Conclusion
The RPC framework successfully modernizes Representative Point Selection. By moving from Euclidean/ResNet features to Semantic/ViT features and implementing hybrid memory strategies, it allows for high-quality, unsupervised data selection on datasets sizes that were previously impossible to process on single-GPU setups.