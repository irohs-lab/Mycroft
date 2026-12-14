# Mycroft: Effective and Efficient External Data Augmentation

This is the official code repository for the TMLR paper **"Mycroft: Effective and Efficient External Data Augmentation"** ([OpenReview](https://openreview.net/forum?id=Lc3Xq2shHM)).

**Mycroft** is a data-sharing protocol designed to identify and share useful external data for augmenting a model trainer's dataset.  

Mycroft leverages gradient and feature similarity techniques to determine the utility of a data owner's dataset for improving a model trainer's performance on their specific task.  

This implementation has been unified to support multiple datasets, models, and training configurations through a single, powerful control script.

---

## Table of Contents
- [Overview](#overview)
- [Supported Experiments](#supported-experiments)
- [Prerequisites](#prerequisites)
- [Dataset Preparation](#dataset-preparation)
- [Running the Mycroft Pipeline](#running-the-mycroft-pipeline)
  - [Step 1: Configure the Experiment](#step-1-configure-the-experiment)
  - [Step 2: Run the Bash Script](#step-2-run-the-bash-script)
  - [Workflow Stages Explained](#workflow-stages-explained)
- [Code Structure](#code-structure)

---

## Overview

The core of the Mycroft pipeline involves two parties: the **Model Trainer (MT)** and the **Data Owner (DO)**.

- The **MT** has a model that performs poorly on a specific subset of their data, called **D_hard**.  
- The **DO** has a large, external dataset that could potentially help the MT.  
- **Mycroft** is the protocol that allows the DO to select a small, highly relevant subset of their data, called **D_useful**, to share with the MT.  
- The MT then retrains their model, augmenting their original data with **D_useful**, leading to improved performance, especially on **D_hard**.

This repository provides the code to simulate this entire workflow from start to finish.

---

## Supported Experiments

The framework is configured to run experiments across a variety of datasets, models, and data selection techniques.

### Datasets
- **DogsVsWolves** – Fine-grained classification task distinguishing between dogs and wolves.  
- **Spawrious** – Dataset designed to test robustness against spurious correlations.
- **Food-101 / UPMC-Food-101** – Natural-image domain transfer setting with data-scarce food categories.

### Models
- **ResNet-50**  
- **ViT-B/16**

### Data Selection Techniques
- **Adaptive Selection (OMP):** Gradient-based selection method.
- **Agnostic Selection (RPC):** Randomly Pivoted Cholesky — selects a small, representative core set capturing the global structure of data distributions.  
- **Voting-based Selection (Unicom):** Feature-based selection method.  
- **Pixel Similarity:** Non-parametric baseline matching $\ell_2$-normalized flattened pixel vectors via cosine similarity and top-$k$ voting.  
- **Random:** Baseline random sampling.  
- **Full:** Shares the entire DO dataset (for comparison).

### Training Configurations
Supports various schedulers, optimizers, epochs, and transfer learning options (pretrained weights, freezing layers).  
All configurations are handled within the main bash script.

---

- ## Prerequisites
  
  All required Python packages for Mycroft are listed in the `env.sh` file included in this repository.  
  
  To set up your environment:  
- Navigate to the directory containing `env.sh`:
- Create the Conda environment by running:
  ```bash
  bash env.sh
  ```
<!--   
  ```
  conda env create -f mycroft.yml
  ```
- Activate the environment:
  
  ```
  conda activate mycroft
  ```
  
  This ensures all dependencies (PyTorch, Torchvision, Pandas, NumPy, PyYAML, scikit-learn, matplotlib, etc.) are installed correctly for running experiments.  
  
### Additional Setup for AARCH-Based Servers (e.g., NVIDIA GH200)

If you are using an AARCH-based server, such as the **NVIDIA GH200** (or any other ARM-based architecture), you may need additional setup steps. In that case, please run the following command to configure the environment:

```bash
bash env.sh
``` -->
---
- ## Dataset Preparation
  Before running experiments, ensure that your datasets are properly organized and accessible.  
- ### Dataset Directory
  By default, **Mycroft expects your datasets to be located in a folder named `datasets/`** at the repository root.  
  
  If the dataset is **not found**, the code will **automatically prompt you to download it**.  
  
  This ensures that all required datasets are present before training begins.  
- ### Path Configuration
  You **must update** the following paths before running experiments:  
- **Home directory:** where results and checkpoints will be saved
- **Source directory:** path to your `src/` folder
- **Dataset directory:** path to your `datasets/` folder
  
  These can be configured at the top of `experiment.sh`. Note: Scripts are given in /scripts folder we are using `experiment.sh` as an example to guide.   
---
- ## Running the Mycroft Pipeline
  
  All experiments are controlled through a single, unified script:  
  
  ```
  bash experiment.sh
  ```
  
---
- ### Step 1: Configure the Experiment
  
  Open `experiment.sh` and edit the configuration section at the top.  
- #### A. Select the Dataset
  
  ```
  EXPERIMENT_DATASET="DogsVsWolves"  # OPTIONS: "DogsVsWolves", "Spawrious", or "Food101"
  ```
- #### B. Update Directory Paths
  
  Set the paths for:  
  
  ```
  home_dir="/path/to/your/home/Mycroft/src"
  mycroft_base_dir="/your/base/path/"
  MT_dataset_dir="/path/to/your/home/Mycroft/datasets"
  DO_dataset_dir="/path/to/your/home/Mycroft/datasets"
  ```
  
  These are used to locate source code, datasets, and store outputs such as results, logs, and model checkpoints.  
- #### C. Activate Workflow Stages
  
  Enable or disable pipeline stages:  
  
  ```
  CREATE_ROOT=true
  CONSTRUCT_TEST_VAL_SPLIT=true
  TRAIN_MT_BASELINE=true
  CONSTRUCT_DHARD=true
  TRAIN_DO=true
  RUN_MYCROFT=true
  CONSTRUCT_D_USEFUL=true
  TRAIN_MT_AUGMENTED=true
  GENERATE_REPORT=true
  ```
- #### D. Set Hyperparameters Carefully
  
  Select hyperparameters to match your **desired model** and **data selection algorithm**.  
  
  Example:  
  
  ```
  # Train MT baseline
  batch_size=128
  lr=8e-6
  epochs=6
  scheduler="WarmupCosine"
  optimizer="AdamW"
  model="resnet50"
  ```
  
  Choosing the correct configuration is key to achieving reproducible and meaningful results.  
  
---
- ### Step 2: Run the Bash Script
  
  Once configured, simply execute:  
  
  ```
  bash experiment.sh
  ```
  
  The script will automatically progress through each active stage, saving:  
- Model checkpoints
- Logs
- Plots
- Final reports
  
  to your results directory (`mycroft_base_dir`).  

---
  ## Workflow Stages Explained

| Stage | Description |
|-------|-------------|
| **CREATE_ROOT** & **CONSTRUCT_TEST_VAL_SPLIT** | Initializes the experiment directory and creates standardized test/validation splits for the Model Trainer (MT). |
| **TRAIN_MT_BASELINE** | Trains the MT’s model on their private dataset. |
| **CONSTRUCT_DHARD** | Identifies hard examples (**D_hard**) where the MT baseline performs poorly. |
| **TRAIN_DO** | Trains the Data Owner (DO) model on their dataset for use in data selection. |
| **RUN_MYCROFT** | Executes the selected data selection algorithm (GradMatch, Unicom, etc.) to rank the DO’s data. |
| **CONSTRUCT_D_USEFUL** | Selects the top-ranked useful samples to create **D_useful** for sharing with MT. |
| **TRAIN_MT_AUGMENTED** | Retrains the MT’s model with **D_useful** added to their dataset. |
| **GENERATE_REPORT** | Compiles results into a CSV report comparing baseline and augmented model performance. |
---
- ## Code Structure
  
  ```
  Mycroft/
  │
  ├── datasets/
  └── src/
      ├── scripts/experiment.sh       # This folder has all the scripts
      ├── training/
      │   ├── train_mt.py             # Model Trainer (MT) training script
      │   ├── train_do.py             # Data Owner (DO) training script
      │   └── utils/                  # Dataset processing, configs, reporting
      │
      └── algorithms/
          ├── RPC/                    # Randomly Pivoted Cholesky
          ├── GradMatch/              # Gradient-based data selection
          ├── Unicom/                 # Feature-based (CLIP) data selection
          └── ...                     # Additional techniques
  ```
  
---
- ### Ensure:
- All dependencies are installed
- Dataset paths are correctly configured
- You select proper hyperparameters in the bash script
  
  Once configured, `experiment.sh` will handle the entire workflow automatically.  