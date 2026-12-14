
import os
import pandas as pd
import numpy as np
import pickle
from tqdm import tqdm
import argparse
import hashlib
import sys
import matplotlib.pyplot as plt

basepath = os.path.join(os.path.dirname(__file__), '..', '..', 'training')
sys.path.append(basepath)
import configs

parser = argparse.ArgumentParser(description='Construct final dataset from RPC retrieval and plot its composition.')

# --- Mycroft Standard Args ---
parser.add_argument('--mycroft_base_dir', required=True)
parser.add_argument('--root_hash_config', required=True)
parser.add_argument('--do_hash_config', required=True)
parser.add_argument('--rpc_hash_config', required=True)
parser.add_argument('--construct_hash_config', required=True)
parser.add_argument('--DO_dataset', required=True)
parser.add_argument('--DO_config', required=True)
parser.add_argument('--seed', type=int)

args = parser.parse_args()
if args.seed is not None:
    np.random.seed(args.seed)

# --- Hash configs to get consistent directory names ---
root_config_str = args.root_hash_config
root_config_hash = hashlib.md5(root_config_str.encode('UTF-8')).hexdigest()
mt_config_dir_name = root_config_str + "_" + root_config_hash
mt_root_directory = os.path.join(args.mycroft_base_dir, mt_config_dir_name)

do_config_str = args.do_hash_config
do_config_hash = hashlib.md5(do_config_str.encode('UTF-8')).hexdigest()

# --- Path to the raw RPC retrieval file ---
rpc_retrievals_folder = "Retrievals/RPC"
rpc_config_str = args.rpc_hash_config
rpc_config_hash = hashlib.md5(rpc_config_str.encode('UTF-8')).hexdigest()
expr_name = f"RPC_{rpc_config_hash}"
expr_dir = os.path.join(mt_root_directory, rpc_retrievals_folder, expr_name)
retrieved_rpc_path = os.path.join(expr_dir, "retrieved_rpc_greedy.pkl")

# --- Path for the final constructed dataset ---
augmented_config_str = args.construct_hash_config
augmented_config_hash = hashlib.md5(augmented_config_str.encode('UTF-8')).hexdigest()

rpc_final_dataset_folder = "RPC" # Let's save the final dataset in its own folder
rpc_final_dataset_dir = os.path.join(mt_root_directory, rpc_final_dataset_folder)
os.makedirs(rpc_final_dataset_dir, exist_ok=True)

print(f"Loading raw RPC retrieved data from: {retrieved_rpc_path}")
if not os.path.exists(retrieved_rpc_path):
    print(f"FATAL ERROR: RPC retrieval file not found!")
    print("Please ensure the main RPC script has been run successfully.")
    sys.exit(1)

# Load the dataframe of selected samples
df_retrieved_rpc = pd.read_pickle(retrieved_rpc_path)

print("Correctly labeling data based on 'img_path'...")
df_retrieved_rpc['data_type'] = np.where(df_retrieved_rpc['img_path'].str.contains('adversarial'), 'adversarial', 'benign')

# Define the path to save the final, constructed dataset
final_dataset_config_name = f"df_{args.DO_dataset}_{args.DO_config}_{augmented_config_hash}_{rpc_config_hash}_{do_config_hash}.pkl"
final_dataset_path = os.path.join(rpc_final_dataset_dir, final_dataset_config_name)

# Save the final dataframe
df_retrieved_rpc.to_pickle(final_dataset_path)
print(f"\nSuccessfully constructed RPC augmented dataset.")
print(f"Saved {len(df_retrieved_rpc)} samples to: {final_dataset_path}")

print("\nGenerating plot for the retrieved RPC set...")

# 1. Perform composition analysis on the final dataframe
composition = df_retrieved_rpc.groupby(['class', 'data_type']).size().unstack(fill_value=0)

# 2. Ensure both 'benign' and 'adversarial' columns exist to prevent plotting errors
if 'benign' not in composition:
    composition['benign'] = 0
if 'adversarial' not in composition:
    composition['adversarial'] = 0

# 3. Extract data for the bar chart
target_classes = sorted(composition.index.tolist())
benign_counts = composition.loc[target_classes, 'benign'].values
adversarial_counts = composition.loc[target_classes, 'adversarial'].values

# Calculate totals for the legend
total_benign = int(sum(benign_counts))
total_adversarial = int(sum(adversarial_counts))
print(f"Plotting totals: Benign = {total_benign}, Adversarial = {total_adversarial}")

# 4. Create the grouped bar plot
x = np.arange(len(target_classes))
width = 0.35
fig, ax = plt.subplots(figsize=(12, 8))

rects1 = ax.bar(x - width/2, benign_counts, width,
                label=f'Benign (Total: {total_benign})',
                color='dodgerblue')

rects2 = ax.bar(x + width/2, adversarial_counts, width,
                label=f'Adversarial (Total: {total_adversarial})',
                color='orangered')

# 5. Add high-quality labels, title, and formatting
ax.set_ylabel('Number of Samples Retrieved', fontsize=12)
ax.set_title('RPC Retrieved Dataset Composition', fontsize=15, weight='bold')
ax.set_xticks(x)
ax.set_xticklabels(target_classes, rotation=45, ha="right", fontsize=11)
ax.legend(fontsize=11)
ax.yaxis.grid(True, linestyle='--', alpha=0.3)

# Add exact numbers on top of each bar
ax.bar_label(rects1, padding=3, fontsize=10)
ax.bar_label(rects2, padding=3, fontsize=10)

fig.tight_layout()

# 6. Save the plot to the same directory as the final dataset
plot_filename = f"retrieved_set_composition_{augmented_config_hash}_{rpc_config_hash}.png"
plot_path = os.path.join(rpc_final_dataset_dir, plot_filename)
plt.savefig(plot_path, dpi=150)
plt.close(fig)

print(f"Saved retrieved set composition plot to: {plot_path}")