import os
import pandas as pd
import numpy as np
import pickle
from glob import glob
from tqdm import tqdm
import argparse
import hashlib
import configs
import matplotlib.pyplot as plt


parser = argparse.ArgumentParser()
parser = argparse.ArgumentParser(description='GradMatch retrieval constructed')
# Mycroft args
parser.add_argument('--checkpoint_idx', type=int, default=1)
parser.add_argument('--mycroft_base_dir')
parser.add_argument('--root_hash_config', type=str)
parser.add_argument('--do_hash_config', type=str)
parser.add_argument('--gradmatch_hash_config', type=str)
parser.add_argument('--construct_hash_config', type=str)
parser.add_argument('--mt_hash_config', type=str)
parser.add_argument('--DO_dataset', type=str)
parser.add_argument('--DO_config', type=str)
parser.add_argument('--MT_dataset', type=str)
parser.add_argument('--MT_config', type=str)
parser.add_argument('--seed', type=int)

args = parser.parse_args()


np.random.seed(args.seed)
# Get paths and construct hash configs

root_config = args.root_hash_config
root_config_hash = (hashlib.md5(root_config.encode('UTF-8')))
mt_config = root_config + "_" + root_config_hash.hexdigest()
# Every file should be created inside this directory
mt_root_directory = os.path.join(args.mycroft_base_dir, mt_config)
do_config = args.do_hash_config
do_config_hash = (hashlib.md5(do_config.encode('UTF-8'))).hexdigest()

# Retrievals dir for GradMatch
gradmatch_retrievals_folder = "Retrievals/GradMatch"
gradmatch_retrievals_dir = os.path.join(mt_root_directory, gradmatch_retrievals_folder)
gradmatch_config = args.gradmatch_hash_config
gradmatch_config_hash = hashlib.md5(gradmatch_config.encode('UTF-8')).hexdigest()
expr_name = f"GradMatch_{gradmatch_config_hash}_{do_config_hash}"
expr_path = os.path.join(mt_root_directory, gradmatch_retrievals_folder)
expr_dir = os.path.join(expr_path, expr_name)

mt_hash_config = args.mt_hash_config
mt_hash_config = (hashlib.md5(mt_hash_config.encode('UTF-8'))).hexdigest()

# Augmented config
augmented_config = args.construct_hash_config
augmented_config_hash = hashlib.md5(augmented_config.encode('UTF-8')).hexdigest()

# Load the DTrain
# DO's dataset path
do_dataset_path = configs.dataset_root_paths[args.DO_dataset]
#TODO change to train
do_train_config = configs.dataset_configs[args.DO_dataset]['train'][args.DO_config]
do_train_path = os.path.join(do_dataset_path, do_train_config)
df_train = pd.read_pickle(do_train_path)

# Load MT_Hard
datasets_folder = "Datasets"
datasets_dir = os.path.join(mt_root_directory, datasets_folder)
val_config = configs.dataset_configs[args.MT_dataset]['val'][args.MT_config]

new_config = f"_val_sub_empirical_{mt_hash_config}.pkl"
dhard_config = val_config.replace(".pkl", new_config)

dhard_path = os.path.join(datasets_dir, dhard_config)


df_dhard = pd.read_pickle(dhard_path)

# Total budget
unique_classes = df_dhard['class'].unique().tolist()
num_unique_classes_df_dhard = len(unique_classes)

ckpt_idx = args.checkpoint_idx
# GradMatch retreived files
retrieved_omp_path = os.path.join(expr_dir, f"OMP_{args.MT_dataset}_{args.DO_dataset}.pkl")
omp = pd.read_pickle(retrieved_omp_path)


# This section correctly assembles the DataFrame that has a mix of benign and adversarial samples
# The problem was how we labeled it after this loop.
df_retrieved_gradmatch = None

for uni_class in unique_classes:
    df_train_class = df_train[df_train['class'] == uni_class]
    if uni_class in omp:    
        all_weights = omp[uni_class]['encountered_weights_dict']
        all_indices = omp[uni_class]['encountered_idxs_dict']
        # By default, use the second ckpt for now
        idx_ckpt_to_use = list(omp[uni_class]['encountered_idxs_dict'].keys())[ckpt_idx]
        # Construct a df_sub_strain which has all retrieved samples
        # then weight by sorted weights and create final df_retrieved
        df_subset = df_train_class.iloc[all_indices[idx_ckpt_to_use]]
        argsort_indices = np.flip(np.argsort(all_weights[idx_ckpt_to_use].numpy()), axis=0)    
        df_subset_weighted = df_subset.iloc[argsort_indices]
        if isinstance(df_retrieved_gradmatch, pd.DataFrame):
            frames = [df_retrieved_gradmatch, df_subset_weighted]
            df_retrieved_gradmatch = pd.concat(frames)
        else:
            df_retrieved_gradmatch = df_subset_weighted
    else:
        print(f"Class {uni_class} does not exist in DO's dataset")

# This creates the 'data_type' column based on whether 'adversarial' is in the 'img_path' string.
df_retrieved_gradmatch['data_type'] = np.where(df_retrieved_gradmatch['img_path'].str.contains('adversarial'), 'adversarial', 'benign')
#
# ===============================================================================


# Save retrieved gradmatch dataset
gradmatch_folder = "GradMatch"
gradmatch_dir = os.path.join(mt_root_directory, gradmatch_folder)
os.makedirs(gradmatch_dir, exist_ok=True)
gradmatch_dataset_config =  f"df_{args.DO_dataset}_{args.DO_config}_{augmented_config_hash}_{gradmatch_config_hash}_{do_config_hash}.pkl"
gradmatch_dataset_path = os.path.join(gradmatch_dir, gradmatch_dataset_config)

df_retrieved_gradmatch.to_pickle(gradmatch_dataset_path)
print(f"Constructed GradMatch augmented dataset at {gradmatch_dataset_path}")

print("\nGenerating plot for the retrieved GradMatch set...")

composition = df_retrieved_gradmatch.groupby(['class', 'data_type']).size().unstack(fill_value=0)

# 2. Ensure both 'benign' and 'adversarial' columns exist to prevent errors if one type was not selected
if 'benign' not in composition:
    composition['benign'] = 0
if 'adversarial' not in composition:
    composition['adversarial'] = 0

# 3. Extract the data needed for the bar chart
target_classes = sorted(composition.index.tolist())
benign_counts = composition.loc[target_classes, 'benign'].values
adversarial_counts = composition.loc[target_classes, 'adversarial'].values

# Calculate totals to display in the legend
total_benign = int(sum(benign_counts))
total_adversarial = int(sum(adversarial_counts))
print(f"Plotting totals: Benign = {total_benign}, Adversarial = {total_adversarial}")

# 4. Create the grouped bar plot
x = np.arange(len(target_classes))
width = 0.35
fig, ax = plt.subplots(figsize=(12, 8))

# Benign bars
rects1 = ax.bar(x - width/2, benign_counts, width, 
                label=f'Benign (Total: {total_benign})', 
                color='dodgerblue')

# Adversarial bars
rects2 = ax.bar(x + width/2, adversarial_counts, width, 
                label=f'Adversarial (Total: {total_adversarial})', 
                color='orangered')

# 5. Add high-quality labels and title
ax.set_ylabel('Number of Samples Retrieved', fontsize=12)
ax.set_title('GradMatch Retrieved Dataset Composition (Benign vs. Adversarial)', fontsize=15, weight='bold')
ax.set_xticks(x)
ax.set_xticklabels(target_classes, rotation=45, ha="right", fontsize=11)
ax.legend(fontsize=11)
ax.yaxis.grid(True, linestyle='--', alpha=0.3)

# Add the exact numbers on top of each bar
ax.bar_label(rects1, padding=3, fontsize=10)
ax.bar_label(rects2, padding=3, fontsize=10)

fig.tight_layout()

# 6. Save the plot
plot_filename = f"retrieved_set_composition_{augmented_config_hash}_{gradmatch_config_hash}.png"
plot_path = os.path.join(gradmatch_dir, plot_filename)
plt.savefig(plot_path, dpi=150)
plt.close(fig)

print(f"Saved retrieved set composition plot to: {plot_path}")