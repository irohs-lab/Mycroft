import os
import argparse
import hashlib
import configs
import pandas as pd
import numpy as np
import yaml
import configs
import matplotlib.pyplot as plt


parser = argparse.ArgumentParser(description='Constructing Random Dhard')
parser.add_argument('--mycroft_base_dir')
parser.add_argument('--root_hash_config')
parser.add_argument('--do_hash_config', type=str)
parser.add_argument('--mt_hash_config', type=str)
parser.add_argument('--construct_hash_config', type=str,)
parser.add_argument('--MT_dataset', type=str)
parser.add_argument('--MT_config', type=str)
parser.add_argument('--DO_dataset', type=str)
parser.add_argument('--DO_config', type=str)
parser.add_argument("--num_candidates", type=int)
parser.add_argument('--per_class_budget', type=int)
parser.add_argument('--seed', default=42, type=int)
args = parser.parse_args()

root_config = args.root_hash_config
root_config_hash = (hashlib.md5(root_config.encode('UTF-8')))
mt_config = root_config + "_" + root_config_hash.hexdigest()
mt_root_directory = os.path.join(args.mycroft_base_dir, mt_config)
args.root_hash_config = root_config_hash.hexdigest()

do_config = args.do_hash_config
do_config_hash = (hashlib.md5(do_config.encode('UTF-8')))
do_config_hash =  do_config_hash.hexdigest()

args.do_hash_config=do_config_hash

full_config = args.construct_hash_config
full_config_hash = hashlib.md5(full_config.encode('UTF-8')).hexdigest()
args.construct_hash_config = full_config_hash 
expr_name = f"Full_{full_config_hash}_{do_config_hash}"

full_retrievals_folder = "Retrievals/Full/"
expr_path = os.path.join(mt_root_directory, full_retrievals_folder)
expr_dir = os.path.join(expr_path, expr_name)
if not os.path.exists(expr_dir):
    os.mkdir(expr_dir)



mt_hash_config = args.mt_hash_config
mt_hash_config = (hashlib.md5(mt_hash_config.encode('UTF-8'))).hexdigest()
args.mt_hash_config = mt_hash_config

datasets_folder = "Datasets"
datasets_dir = os.path.join(mt_root_directory, datasets_folder)
val_config = configs.dataset_configs[args.MT_dataset]['val'][args.MT_config]

#new_config = f"_test_sub_empirical_{mt_hash_config}.pkl"
new_config = f"_val_sub_empirical_{mt_hash_config}.pkl"
dhard_config = val_config.replace(".pkl", new_config)

val_path = os.path.join(datasets_dir, dhard_config)
dhard_path = val_path
args.dhard_path = dhard_path
print("Dhard path is ", dhard_path)
# Load DHard
df_dhard = pd.read_pickle(dhard_path)



full_folder = "Full"
full_dir = os.path.join(mt_root_directory, full_folder)
full_retrievals_dir = os.path.join(mt_root_directory, full_retrievals_folder)
full_dataset_config =  f"df_{args.DO_dataset}_{args.DO_config}_{full_config_hash}_{full_config_hash}_{do_config_hash}.pkl"
full_dataset_path = os.path.join(full_dir, full_dataset_config)
full_retrievals_path = os.path.join(expr_dir, full_dataset_config)

# Create and save YAML file
expr_config_dict = {}
all_args = args._get_kwargs()
expr_config_dict = {tup[0]:tup[1] for tup in all_args}
yaml_file = os.path.join(expr_dir, "Config.yaml")
with open(yaml_file, 'w') as yaml_out:
    yaml.dump(expr_config_dict, yaml_out)

# Load DO_train dataset
dataset_root = configs.dataset_root_paths[args.DO_dataset]
train_dataset_config = configs.dataset_configs[args.DO_dataset]['train'][args.DO_config]
train_path = os.path.join(dataset_root, train_dataset_config)
df_train = pd.read_pickle(train_path)

do_train_classes = df_train['class'].unique()
unique_classes = df_dhard['class'].unique().tolist()
# Sample d_hard_budget samples from each class - classwise

df_useful = None

for uni_class in unique_classes:

    df_dhard_class = df_dhard[df_dhard['class'] == uni_class]
    budget = len(df_dhard_class) * args.num_candidates
    if uni_class not in do_train_classes:
        print(f"Label {uni_class} not found in df_train")
        continue 
    df_temp = df_train[df_train['class'] == uni_class]
    print(f"Class {uni_class} has {len(df_temp)} samples")
    df_useful_temp = df_temp

    if isinstance(df_useful, pd.DataFrame):
        frames = [df_useful, df_useful_temp]
        df_useful = pd.concat(frames)
    else:
        df_useful = df_useful_temp
        

df_useful.to_pickle(full_dataset_path)
df_useful.to_pickle(full_retrievals_path)
# Created random 
print(f"Created df_full_useful at {full_dataset_path}")
print("\nGenerating plot for the created Random Full retrieval set...")

# 1. Add data_type column to both datasets
df_useful['data_type'] = 'benign'
df_dhard['data_type'] = 'adversarial'
df_combined = pd.concat([df_useful, df_dhard])

# 2. Group by class and data_type
composition = df_combined.groupby(['class', 'data_type']).size().unstack(fill_value=0)

# 3. Ensure both 'benign' and 'adversarial' columns exist
if 'benign' not in composition:
    composition['benign'] = 0
if 'adversarial' not in composition:
    composition['adversarial'] = 0

# 4. Extract data
target_classes = sorted(composition.index.tolist())
benign_counts = composition.loc[target_classes, 'benign'].values
adversarial_counts = composition.loc[target_classes, 'adversarial'].values

total_benign = int(sum(benign_counts))
total_adversarial = int(sum(adversarial_counts))
print(f"Plotting totals: Benign = {total_benign}, Adversarial = {total_adversarial}")

# 5. Bar plot
x = np.arange(len(target_classes))
width = 0.35
fig, ax = plt.subplots(figsize=(12, 8))

rects1 = ax.bar(x - width/2, benign_counts, width, 
                label=f'Benign (Total: {total_benign})', 
                color='dodgerblue')

rects2 = ax.bar(x + width/2, adversarial_counts, width, 
                label=f'Adversarial (Total: {total_adversarial})', 
                color='orangered')

ax.set_ylabel('Number of Samples', fontsize=12)
ax.set_title('Random Full Retrieved Dataset Composition', fontsize=15, weight='bold')
ax.set_xticks(x)
ax.set_xticklabels(target_classes, fontsize=11, rotation=45)
ax.legend(fontsize=11)
ax.yaxis.grid(True, linestyle='--', alpha=0.3)

ax.bar_label(rects1, padding=3, fontsize=10)
ax.bar_label(rects2, padding=3, fontsize=10)

fig.tight_layout()

# 6. Save the plot
plot_filename = f"retrieved_set_composition_{full_config_hash}_{full_config_hash}_{do_config_hash}.png"
plot_path = os.path.join(full_dir, plot_filename)
plt.savefig(plot_path, dpi=300)
plt.close(fig)

print(f"Saved retrieved set composition plot to: {plot_path}")