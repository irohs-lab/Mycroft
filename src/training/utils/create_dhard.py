import os
import argparse
import hashlib
import configs
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# -----------------------------
# Argument Parsing
# -----------------------------
parser = argparse.ArgumentParser(description='Construct D_hard and D_hard_sub datasets')
parser.add_argument('--mycroft_base_dir')
parser.add_argument('--root_hash_config', type=str)
parser.add_argument('--mt_hash_config', type=str)
parser.add_argument('--original_dataset', type=str)
parser.add_argument('--original_config', type=str)
parser.add_argument('--trainer_type', type=str)
parser.add_argument('--bottom_k', type=int)
parser.add_argument('--per_class_budget', type=int)
parser.add_argument('--seed', type=int)
args = parser.parse_args()

# -----------------------------
# Path and Config Setup
# -----------------------------
root_config = args.root_hash_config
root_config_hash = hashlib.md5(root_config.encode('UTF-8')).hexdigest()
mt_config = f"{root_config}_{root_config_hash}"
mt_root_directory = os.path.join(args.mycroft_base_dir, mt_config)

datasets_dir = os.path.join(mt_root_directory, "Datasets")
expr_config = args.mt_hash_config
expr_hash = hashlib.md5(expr_config.encode('UTF-8')).hexdigest()
expr_name = f"{args.trainer_type}_{expr_hash}"
expr_dir = os.path.join(mt_root_directory, expr_name)

# -----------------------------
# Load Misclassification Stats
# -----------------------------
stats_path = os.path.join(expr_dir, "Metrics/agg_class_stats.pkl")
stats = pd.read_pickle(stats_path)
print(f"Loaded stats from: {stats_path}")

# -----------------------------
# Load Validation Set
# -----------------------------
original_dataset_path = configs.dataset_root_paths[args.original_dataset]
original_val_config = configs.dataset_configs[args.original_dataset]['val'][args.original_config]
original_val_config = original_val_config.replace(".pkl", "_val.pkl")
original_val_dataset_path = os.path.join(mt_root_directory, "Datasets")
original_val_path = os.path.join(original_val_dataset_path, original_val_config)

df_val = pd.read_pickle(original_val_path)
print(f"Loaded validation set from: {original_val_path}")

# -----------------------------
# Extract Misclassified Samples (D_hard)
# -----------------------------
pred_masks = stats['prediction_masks']['best']
predicted_labels = stats['predicted_labels']['best']
uni_labels = sorted(df_val['label'].unique())
df_dhard = None

for lab in uni_labels:
    df_temp = df_val[df_val['label'] == lab].copy()
    df_temp.insert(3, 'pred_label', predicted_labels[lab])
    df_dhard_temp = df_temp[~pred_masks[lab]]
    df_dhard = pd.concat([df_dhard, df_dhard_temp]) if isinstance(df_dhard, pd.DataFrame) else df_dhard_temp

print(f"Total misclassified samples (D_hard size): {len(df_dhard)}")

# -----------------------------
# Identify "Thrash" Classes
# -----------------------------
if args.original_dataset.lower() == 'food101':
    thrashed_classes = ['french_onion_soup', 'hot_and_sour_soup', 'pho', 'takoyaki',
                        'churros', 'beignets', 'lobster_bisque', 'sashimi',
                        'clam_chowder', 'onion_rings']
elif args.original_dataset == 'Imagenet':
    thrashed_classes = ['Welsh springer spaniel','Bedlington terrier','Pomeranian','pug, pug-dog',
                        'African hunting dog, hyena dog, Cape hunting dog, Lycaon pictus',
                        'Bernese mountain dog','Boston bull, Boston terrier','Leonberg',
                        'Samoyed, Samoyede','borzoi, Russian wolfhound']
elif args.original_dataset == 'DogsVsWolves':
    thrashed_classes = ['dogs', 'wolves']
else:
    print(f"Dataset '{args.original_dataset}' not hardcoded. Using all classes as thrash.")
    thrashed_classes = df_val['class'].unique().tolist()

print(f"Identified thrash classes: {thrashed_classes}")
df_dhard_sub = df_dhard[df_dhard['class'].isin(thrashed_classes)]

# -----------------------------
# Subsample per-class budget → D_hard_sub (Augmentation Set)
# -----------------------------
aug_num = args.per_class_budget
seed = args.seed
dhard_labels = df_dhard_sub['label'].unique().tolist()
df_dhard_sub_aug = None

for lab in dhard_labels:
    df_temp = df_dhard_sub[df_dhard_sub['label'] == lab]
    if len(df_temp) < aug_num:
        print(f"Not enough samples for label {lab}. Found {len(df_temp)}, need {aug_num}. Using all.")
        df_sampled = df_temp.sample(n=len(df_temp), random_state=seed)
    else:
        df_sampled = df_temp.sample(n=aug_num, random_state=seed)
    df_dhard_sub_aug = pd.concat([df_dhard_sub_aug, df_sampled]) if isinstance(df_dhard_sub_aug, pd.DataFrame) else df_sampled

# -----------------------------
# Compute Remaining Samples → D_hard_remaining
# -----------------------------
df_dhard_sub_remaining = df_dhard_sub[~df_dhard_sub.index.isin(df_dhard_sub_aug.index)]

# -----------------------------
# Save Outputs
# -----------------------------
os.makedirs(original_val_dataset_path, exist_ok=True)

# Save remaining misclassified samples
new_config = f"_empirical_{expr_hash}.pkl"
dhard_config_path = os.path.join(original_val_dataset_path, original_val_config.replace(".pkl", new_config))
df_dhard_sub_remaining.reset_index(drop=True).to_pickle(dhard_config_path)
print(f"D_hard (remaining) saved: {len(df_dhard_sub_remaining)} samples → {dhard_config_path}")

# Save sampled budgeted subset
new_config_sub = f"_sub_empirical_{expr_hash}.pkl"
dhard_sub_config_path = os.path.join(original_val_dataset_path, original_val_config.replace(".pkl", new_config_sub))
df_dhard_sub_aug.reset_index(drop=True).to_pickle(dhard_sub_config_path)
print(f"D_hard_sub (budgeted) saved: {len(df_dhard_sub_aug)} samples → {dhard_sub_config_path}")

# -----------------------------
# Plot Statistics
# -----------------------------
print("\nGenerating statistics plot...")

target_classes = thrashed_classes
plot_data = {
    'Total in Val': [], 'Misclassified': [],
    'Dhard Sub (Sampled)': [], 'Dhard (Remaining)': []
}

for class_name in target_classes:
    plot_data['Total in Val'].append(len(df_val[df_val['class'] == class_name]))
    plot_data['Misclassified'].append(len(df_dhard[df_dhard['class'] == class_name]))
    plot_data['Dhard Sub (Sampled)'].append(len(df_dhard_sub_aug[df_dhard_sub_aug['class'] == class_name]))
    plot_data['Dhard (Remaining)'].append(len(df_dhard_sub_remaining[df_dhard_sub_remaining['class'] == class_name]))

x = np.arange(len(target_classes))
width = 0.2
fig, ax = plt.subplots(figsize=(15, 8))

rects1 = ax.bar(x - width*1.5, plot_data['Total in Val'], width, label='Total in Val')
rects2 = ax.bar(x - width*0.5, plot_data['Misclassified'], width, label='Misclassified (D_hard)')
rects3 = ax.bar(x + width*0.5, plot_data['Dhard Sub (Sampled)'], width, label='Sampled for Augmentation')
rects4 = ax.bar(x + width*1.5, plot_data['Dhard (Remaining)'], width, label='Remaining D_hard')

for rects in [rects1, rects2, rects3, rects4]:
    ax.bar_label(rects, padding=3, fontsize=8)

ax.set_ylabel('Number of Images')
ax.set_title('D_hard Construction Statistics by Class')
ax.set_xticks(x)
ax.set_xticklabels(target_classes, rotation=45, ha="right")
ax.legend()
fig.tight_layout()

plot_filename = f"dhard_construction_stats_{expr_hash}.png"
plot_path = os.path.join(original_val_dataset_path, plot_filename)
plt.savefig(plot_path)
plt.close(fig)

print(f"Statistics plot saved to {plot_path}")
