import argparse
import os
import yaml
from glob import glob
from collections import defaultdict
import random
import shutil
import time
import warnings
import pickle
import numpy as np
import pandas as pd
from dataset import CustomImageDataset
import torch
import hashlib
import configs


parser = argparse.ArgumentParser()

parser = argparse.ArgumentParser(description='PyTorch ImageNet Training')
parser.add_argument('--seed', type=int, help="seed for pandas sampling", default=42)

parser.add_argument('--num_candidates', type=int)
parser.add_argument('--d_hard_budget', type=int)
# Mycroft args
parser.add_argument('--mycroft_base_dir')
parser.add_argument('--root_hash_config', type=str)
parser.add_argument('--do_hash_config', type=str)
parser.add_argument('--unicom_hash_config', type=str)
parser.add_argument('--construct_hash_config', type=str)
parser.add_argument('--mt_hash_config', type=str)
parser.add_argument("--top_k", type=int)
parser.add_argument('--DO_dataset', type=str)
parser.add_argument('--DO_config', type=str)
parser.add_argument('--MT_dataset', type=str)
parser.add_argument('--MT_config', type=str)
parser.add_argument('--voting_scheme', type=str)
parser.add_argument('--retrieve_diff_classes', type=str)



# Use config files
args = parser.parse_args()
if args.retrieve_diff_classes == "True":
    args.retrieve_diff_classes = True
    print("set to true")
else:
    args.retrieve_diff_classes = False
    print("set to false")

np.random.seed(args.seed)
# Get paths and construct hash configs

root_config = args.root_hash_config
root_config_hash = (hashlib.md5(root_config.encode('UTF-8')))
mt_config = root_config + "_" + root_config_hash.hexdigest()
# Every file should be created inside this directory
mt_root_directory = os.path.join(args.mycroft_base_dir, mt_config)
do_config = args.do_hash_config
do_config_hash = (hashlib.md5(do_config.encode('UTF-8')))
do_config_hash = do_config_hash.hexdigest()

# Retrievals dir for unicom
unicom_retrievals_folder = "Retrievals/Unicom"
unicom_retrievals_dir = os.path.join(mt_root_directory, unicom_retrievals_folder)
unicom_config = args.unicom_hash_config
unicom_config_hash = hashlib.md5(unicom_config.encode('UTF-8')).hexdigest()
expr_name = f"Unicom_{unicom_config_hash}_{do_config_hash}"
expr_path = os.path.join(mt_root_directory, unicom_retrievals_folder)
expr_dir = os.path.join(expr_path, expr_name)

mt_hash_config = args.mt_hash_config
mt_hash_config = (hashlib.md5(mt_hash_config.encode('UTF-8'))).hexdigest()

datasets_folder = "Datasets"
datasets_dir = os.path.join(mt_root_directory, datasets_folder)
val_config = configs.dataset_configs[args.MT_dataset]['val'][args.MT_config]


#new_config = f"_test_empirical_{mt_hash_config}.pkl"
new_config = f"_val_empirical_{mt_hash_config}.pkl"
dhard_config = val_config.replace(".pkl", new_config)

dhard_path = os.path.join(datasets_dir, dhard_config)

df_dhard = pd.read_pickle(dhard_path)
dhard_classes = df_dhard['class'].unique().tolist()

val_config = val_config.replace(".pkl", "_test.pkl")
mt_val_path = os.path.join(datasets_dir, val_config)
df_mt_val = pd.read_pickle(mt_val_path)

# Augmented config
augmented_config = args.construct_hash_config
augmented_config_hash = hashlib.md5(augmented_config.encode('UTF-8')).hexdigest()

retrieved_config = f"{args.DO_dataset}_{args.DO_config}"
retrieved_config_path = os.path.join(expr_dir, retrieved_config)
# Read in top-k stuff
pred_index_path = retrieved_config_path + "_pred_index.t"
pred_label_path = retrieved_config_path + "_pred_label.t"
query_label_path = retrieved_config_path + "_query_label.t"

# pred_index = torch.load(pred_index_path)
# pred_label = torch.load(pred_label_path)
# query_label = torch.load(query_label_path)
pred_index = torch.load(pred_index_path, weights_only=False)
pred_label = torch.load(pred_label_path, weights_only=False)
query_label = torch.load(query_label_path, weights_only=False)


topk = args.num_candidates
tot_required = args.d_hard_budget

# Load the DTrain
# DO's dataset path
do_dataset_path = configs.dataset_root_paths[args.DO_dataset]
do_train_config = configs.dataset_configs[args.DO_dataset]['train'][args.DO_config]
do_train_path = os.path.join(do_dataset_path, do_train_config)
df_train = pd.read_pickle(do_train_path)

print("topk: ", topk)


if args.voting_scheme == 'borda-count':
    # For loop for N classes of Borda Count
    all_dhard_classes = np.unique(query_label[0])
    all_candidates_votes = {}

    for unique_class in all_dhard_classes:
        class_indices = np.where(query_label[0] == unique_class)[0]
        class_votes = pred_index[0:topk, class_indices]

        # BORDA count implementation
        candidates_votes = {}
        all_candidates = np.unique(class_votes)
        for cand in all_candidates:
            candidates_votes[cand] = 0

        # Get weighted count of each candidate per vote
        tot_prefs = class_votes.shape[0]
        for pref_order in range(class_votes.shape[0]):
            for voter_id in range(class_votes.shape[1]):
                chosen_candidate = class_votes[pref_order, voter_id]
                weighted_votes = tot_prefs - 1 - pref_order
                candidates_votes[chosen_candidate]+= weighted_votes

        # Sort candidates
        counts = np.asarray(list(candidates_votes.values()))
        sorted_indices = np.flip(np.argsort(counts))
        # Make new dictionary with those values
        candidates_votes_sorted = {}
        curr_keys = list(candidates_votes.keys())
        for idx in sorted_indices:
            key = curr_keys[idx]
            candidates_votes_sorted[key] = candidates_votes[key]

        # Append dict
        all_candidates_votes[unique_class] = candidates_votes_sorted
    # While loop to select enough candidates to fill the budget
    # Remove all repeats (remove lowest ranked ones)
    all_candidates_classes = defaultdict(list)
    for unique_class in all_candidates_votes.keys():
        # Iterate over every candidate they voted for
        for i, cand in enumerate(all_candidates_votes[unique_class].keys()):
            all_candidates_classes[cand].append((unique_class, (i, cand)))  # (class, (ranking, candidate))

    # Remove bottom layered repeats from their respective dictionaries
    for cand in all_candidates_classes.keys():
        # Check if this candidate was repeated across classes
        if len(all_candidates_classes[cand]) > 1:
            # Yes
            # Sort by preference and pop all but one 
            all_class_voters = all_candidates_classes[cand].copy()
            all_class_voters = sorted(all_class_voters, key=lambda x: x[1][0])
            # Remove all starting from second position
            for voter in all_class_voters[1:]:
                all_candidates_votes[voter[0]].pop(voter[1][1])

    # Now select per_class_budget samples from each list and return them
    d_useful = []
    for unique_class in all_candidates_votes:
        all_rankings = list(all_candidates_votes[unique_class].keys())
        budgeted_rankings = all_rankings[0:tot_required]
        d_useful.append(budgeted_rankings)
            
    # Merge d_useful
    d_useful = [ele for class_budget in d_useful for ele in class_budget]
    print("Size of D_useful is : ",len(d_useful) )

elif args.voting_scheme == 'Top_k_veto':
    # Remove indices for classes which are not in MT's model
    mt_classes = df_mt_val['class'].unique().tolist()
    train_classes = df_train['class'].unique().tolist()
    mutual_classes = list(set(mt_classes) & set(train_classes))
    mutual_labels = df_train[df_train['class'].isin(mutual_classes)]['label'].unique().tolist()
    
    p_label = pred_label.T
    mask = np.isin(p_label, mutual_labels)
    p_label = p_label.tolist()
    for i in range(len(p_label)):
        p_label[i] = [lab for j, lab in enumerate(p_label[i]) if mask[i][j]]

    p_index = pred_index.T
    p_index = p_index.tolist()
    for i in range(len(p_index)):
        p_index[i] = [lab for j, lab in enumerate(p_index[i]) if mask[i][j]]

    
    if not args.retrieve_diff_classes:
        dhard_labels = query_label[0]
        mask = []
        for i in range(len(p_label)):
            t_mask = [True if lab == dhard_labels[i] else False for lab in p_label[i]]
            mask.append(t_mask)
        # Remove non-same classes
        for i in range(len(p_label)):
            p_label[i] = [lab for j, lab in enumerate(p_label[i]) if mask[i][j]]
        for i in range(len(p_index)):
            
            p_index[i] = [lab for j, lab in enumerate(p_index[i]) if mask[i][j]]
    
    # # Select top-k from each dhard sample
    # top_k_retrieved = []
    # for i in range(len(p_index)):
    #     t_topk = p_index[i][0:topk]
    #     top_k_retrieved.append(t_topk)

    # top_k_retrieved = [item for sublist in top_k_retrieved for item in sublist]
    # d_useful = np.asarray(list(set(top_k_retrieved)))

    #UPDATED LOGIC FOR SET BUDGET (23/10/2025)
    print(f"Applying 'Top_k_veto' voting scheme with a budget of {args.num_candidates} per class.")

    # 1. Gather all retrieved indices, grouped by the class of the D_hard image that retrieved them.
    votes_by_class = defaultdict(list)
    dhard_labels = query_label[0] # Get the class label for each D_hard image
    for i in range(len(dhard_labels)):
        querier_class = dhard_labels[i]
        # p_index[i] contains all candidates retrieved by the i-th D_hard image
        votes_by_class[querier_class].extend(p_index[i])
        
    # 2. For each class, count the votes and select the top N candidates.
    final_indices = []
    print("\n--- Vote Counts and Selection per Class ---")
    for querier_class, all_retrieved_indices in sorted(votes_by_class.items()):
        
        # Count occurrences of each candidate index
        candidate_counts = defaultdict(int)
        for idx in all_retrieved_indices:
            candidate_counts[idx] += 1
            
        # Sort candidates by vote count in descending order
        sorted_candidates = sorted(candidate_counts.items(), key=lambda item: item[1], reverse=True)
        
        # Get the budget from the script's arguments
        budget = args.num_candidates
        
        print(f"Class '{querier_class}': Found {len(sorted_candidates)} unique candidates. Selecting top {budget}.")
        
        # Take the top N candidates up to the budget
        top_candidates_for_class = [c[0] for c in sorted_candidates[:budget]]
        
        # Add the selected indices to our final list
        final_indices.extend(top_candidates_for_class)

    # 3. Create the final set of unique indices and assign it to d_useful
    # Using set() handles cases where an image is a top candidate for multiple classes
    d_useful = np.asarray(list(set(final_indices)))
    
    print(f"\nTotal unique images selected across all classes: {len(d_useful)}")

df_retrieved = df_train.iloc[d_useful]

# Save df_retrieved
unicom_folder = "Unicom"
unicom_dir = os.path.join(mt_root_directory, unicom_folder)
unicom_dataset_config =  f"df_{args.DO_dataset}_{args.DO_config}_{augmented_config_hash}_{unicom_config_hash}_{do_config_hash}.pkl"
unicom_dataset_path = os.path.join(unicom_dir, unicom_dataset_config)
df_retrieved.to_pickle(unicom_dataset_path)
print(f"Constructed unicom augmented dataset at {unicom_dataset_path}")

# --- START: Plotting Section for Unicom ---
import matplotlib.pyplot as plt

print("\nGenerating plot for the created Unicom retrieval set...")

if not df_retrieved.empty:
    df_retrieved['data_type'] = np.where(df_retrieved['img_path'].str.contains('adversarial'), 'adversarial', 'benign')

    # 1. Group the retrieved dataframe by its class and the NEWLY DERIVED data_type.
    composition = df_retrieved.groupby(['class', 'data_type']).size().unstack(fill_value=0)

    # 2. Ensure both 'benign' and 'adversarial' columns exist to prevent plotting errors
    if 'benign' not in composition:
        composition['benign'] = 0
    if 'adversarial' not in composition:
        composition['adversarial'] = 0

    # 3. Extract data for the grouped bar chart
    target_classes = sorted(composition.index.tolist())
    benign_counts = composition.loc[target_classes, 'benign'].values
    adversarial_counts = composition.loc[target_classes, 'adversarial'].values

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
    ax.set_title('Unicom Retrieved Set Composition (Benign vs. Adversarial)', fontsize=15, weight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(target_classes, rotation=45, ha="right", fontsize=11)
    ax.legend(fontsize=11)
    ax.yaxis.grid(True, linestyle='--', alpha=0.3)

    # Add the exact numbers on top of each bar
    ax.bar_label(rects1, padding=3, fontsize=10)
    ax.bar_label(rects2, padding=3, fontsize=10)

    fig.tight_layout()

    # 6. Save the plot
    plot_filename = f"retrieved_set_composition_{augmented_config_hash}_{unicom_config_hash}.png"
    plot_path = os.path.join(unicom_dir, plot_filename)
    plt.savefig(plot_path, dpi=300)
    plt.close(fig)

    print(f"Saved retrieved set composition plot to: {plot_path}")
else:
    print("WARNING: The retrieved dataframe is empty. Skipping plot generation.")