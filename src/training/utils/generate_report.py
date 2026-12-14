import argparse
import os
import hashlib
import pandas as pd
import csv
from pathlib import Path
import pickle
import sys
import shutil
import numpy as np

# --- Helper and Data Extraction Functions (These are correct) ---
def get_root_dir(base_dir, root_hash_config):
    h = hashlib.md5(root_hash_config.encode('UTF-8')).hexdigest()
    return Path(base_dir) / f"{root_hash_config}_{h}"
def get_expr_dir(root_dir, trainer_type, hash_config_str):
    h = hashlib.md5(hash_config_str.encode('UTF-8')).hexdigest()
    return root_dir / f"{trainer_type}_{h}"
def find_best_epoch_metrics(metrics_df):
    if metrics_df is None or metrics_df.empty: return None
    val_acc_col = 'val_acc1_all' if 'val_acc1_all' in metrics_df.columns else 'val_acc1'
    if val_acc_col in metrics_df.columns:
        best_idx = metrics_df[val_acc_col].idxmax()
        return metrics_df.loc[best_idx]
    return None
def read_config_from_file(filepath):
    try:
        with open(filepath, 'r') as f: return f.read().strip()
    except FileNotFoundError:
        print(f"FATAL: Config file not found at {filepath}.", file=sys.stderr)
        return None
def copy_plot_to_reports(original_path_str, reports_dir, new_prefix):
    if not original_path_str or original_path_str == "N/A": return
    original_path = Path(original_path_str)
    if not original_path.exists():
        print(f"WARNING: Plot not found: {original_path}", file=sys.stderr)
    else:
        destination_path = reports_dir / f"{new_prefix}_{original_path.name}"
        try: shutil.copy2(original_path, destination_path); print(f"Copied plot to: {destination_path}")
        except Exception as e: print(f"WARNING: Could not copy plot. Error: {e}", file=sys.stderr)
def analyze_dhard_stats(root_dir, mt_baseline_unhashed_config, class_names):
    print("Analyzing DHard stats...")
    try:
        datasets_dir = root_dir / "Datasets"; mt_hash = hashlib.md5(mt_baseline_unhashed_config.encode('UTF-8')).hexdigest()
        val_file = next(datasets_dir.glob("*_val.pkl"))
        dhard_rem_file = next(datasets_dir.glob(f"*_val_empirical_{mt_hash}.pkl"))
        dhard_sub_file = next(datasets_dir.glob(f"*_val_sub_empirical_{mt_hash}.pkl"))
        df_val, df_dhard_rem, df_dhard_sub = pd.read_pickle(val_file), pd.read_pickle(dhard_rem_file), pd.read_pickle(dhard_sub_file)
        df_dhard_total = pd.concat([df_dhard_rem, df_dhard_sub])
        stats = {cn: {'total_val': len(df_val[df_val['class'] == cn]), 'misclassified': len(df_dhard_total[df_dhard_total['class'] == cn]), 'not_shared': len(df_dhard_rem[df_dhard_rem['class'] == cn])} for cn in class_names}
        plot_file = next(datasets_dir.glob(f"dhard_construction_stats_*.png"), None)
        stats['plot_path'] = str(plot_file.resolve()) if plot_file else "N/A"
        print("... DHard stats analysis successful.")
        return stats
    except (FileNotFoundError, StopIteration) as e:
        print(f"WARNING: Could not analyze DHard stats. Error: {e}", file=sys.stderr); return None
def analyze_retrieval_stats(root_dir, args, class_names):
    technique = args.augmentation_technique; print(f"Analyzing {technique} retrieval stats...")
    try:
        retrieval_dir = root_dir / technique
        construct_hash = hashlib.md5(args.construct_hash_config.encode('UTF-8')).hexdigest()
        technique_hash = hashlib.md5(args.technique_hash_config.encode('UTF-8')).hexdigest()
        do_hash = hashlib.md5(args.do_hash_config_unhashed.encode('UTF-8')).hexdigest()
        pkl_filename = f"df_{args.do_dataset}_{args.do_config}_{construct_hash}_{technique_hash}_{do_hash}.pkl"
        df_retrieved = pd.read_pickle(retrieval_dir / pkl_filename)
        plot_file_path = next(retrieval_dir.glob('retrieved_set_composition_*.png'), None)
        stats = {}
        composition = df_retrieved.groupby(['class', 'data_type']).size().unstack(fill_value=0) if 'data_type' in df_retrieved.columns else df_retrieved.groupby('class').size().to_frame('benign')
        for cn in class_names:
            stats[cn] = {'benign': composition.loc[cn, 'benign'] if 'benign' in composition.columns and cn in composition.index else 0, 'adversarial': composition.loc[cn, 'adversarial'] if 'adversarial' in composition.columns and cn in composition.index else 0}
        stats['plot_path'] = str(plot_file_path.resolve()) if plot_file_path else "N/A"
        print(f"... {technique} stats analysis successful."); return stats
    except (FileNotFoundError, KeyError) as e:
        print(f"WARNING: Could not analyze {technique} retrieval stats. Error: {e}.", file=sys.stderr); return None
def analyze_pretraining_stats(mt_augmented_dir, class_names, class_map):
    print("Analyzing pre-training stats from MT_Augmented run...")
    try:
        with open(mt_augmented_dir / "Metrics/agg_class_stats.pkl", 'rb') as f: agg_stats = pickle.load(f)
        pre_train_dhard = agg_stats.get('accuracy', {}).get('pre_training_dhard', {})
        pre_train_dhard_sub = agg_stats.get('accuracy', {}).get('pre_training_dhard_sub', {})
        stats = {}
        for label, name in class_map.items():
            if name in class_names:
                stats[name] = {'dhard_acc': pre_train_dhard.get(label, 'N/A'), 'dhard_sub_acc': pre_train_dhard_sub.get(label, 'N/A')}
        print("... Pre-training stats analysis successful."); return stats
    except Exception as e:
        print(f"WARNING: Could not analyze MT_Augmented pre-training stats: {e}", file=sys.stderr); return None

# --- Main Report Generation Function ---
def main(args):
    print(f"--- Starting Report Generation for Seed {args.seed} ---")
    reports_dir = Path(args.mycroft_base_dir) / "Final_Reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    mt_baseline_unhashed_config = read_config_from_file(args.mt_baseline_config_file)
    do_baseline_unhashed_config = read_config_from_file(args.do_baseline_config_file)
    mt_augmented_unhashed_config = read_config_from_file(args.mt_augmented_config_file)
    if not all([mt_baseline_unhashed_config, do_baseline_unhashed_config, mt_augmented_unhashed_config]): return

    root_dir = get_root_dir(args.mycroft_base_dir, args.root_hash_config)
    mt_baseline_dir = get_expr_dir(root_dir, "MT_Baseline", mt_baseline_unhashed_config)
    do_baseline_dir = get_expr_dir(root_dir, "DO", do_baseline_unhashed_config)
    aug_hash_str = f"{mt_augmented_unhashed_config}_{args.do_hash_config_unhashed}_{args.construct_hash_config}_{args.technique_hash_config}"
    mt_augmented_dir = get_expr_dir(root_dir, "MT_Augmented", aug_hash_str)

    try:
        datasets_dir = root_dir / "Datasets"
        val_file = next(datasets_dir.glob("*_val.pkl"))
        df_val = pd.read_pickle(val_file)
        class_map = {label: name for label, name in zip(df_val['label'], df_val['class'])}
        if args.thrash_classes:
            class_names = args.thrash_classes.split(',')
        else:
            class_names = sorted(df_val['class'].unique().tolist())
        print(f"Reporting for classes: {class_names}")
    except (StopIteration, FileNotFoundError) as e:
        print(f"FATAL: Could not find validation pkl file: {e}. Exiting."); return

    try: mt_base_best = find_best_epoch_metrics(pd.read_csv(mt_baseline_dir / "Metrics/train_val_metrics_detailed.csv"))
    except FileNotFoundError: mt_base_best = None
    dhard_stats = analyze_dhard_stats(root_dir, mt_baseline_unhashed_config, class_names)
    try: do_base_best = find_best_epoch_metrics(pd.read_csv(do_baseline_dir / "Metrics/train_val_metrics.csv"))
    except FileNotFoundError: do_base_best = None
    retrieval_stats = analyze_retrieval_stats(root_dir, args, class_names)
    pretrain_stats = analyze_pretraining_stats(mt_augmented_dir, class_names, class_map)
    try: mt_aug_best = find_best_epoch_metrics(pd.read_csv(mt_augmented_dir / "Metrics/train_val_metrics_detailed.csv"))
    except FileNotFoundError: mt_aug_best = None
    print("--- Data Extraction Complete ---")

    def f(v, p=2): return f"{v:.{p}f}%" if pd.notna(v) and isinstance(v, (float, np.floating, int)) else 'N/A'

    rows = []
    
    # MT Baseline Per-Class Metrics
    mt_base_metrics = []
    for name in class_names:
        value = f(mt_base_best.get(f'val_acc1_{name}')) if mt_base_best is not None else 'N/A'
        mt_base_metrics.append((f'Val Acc.({name}):', value))

    # DHard Construction Per-Class Metrics
    dhard_metrics = []
    if dhard_stats:
        for name in class_names:
            stats = dhard_stats.get(name, {})
            dhard_metrics.append((f'Total in Val({name}):', stats.get('total_val', 'N/A')))
            dhard_metrics.append((f'Total Mispredicted({name}):', stats.get('misclassified', 'N/A')))
            dhard_metrics.append((f'Not Shared:', stats.get('not_shared', 'N/A')))

    # Mycroft/DUseful Per-Class Metrics
    mycroft_metrics = []
    if retrieval_stats:
        for name in class_names:
            stats = retrieval_stats.get(name, {})
            mycroft_metrics.append((f'Benign({name}):', stats.get('benign', 'N/A')))
            mycroft_metrics.append((f'Adversarial({name}):', stats.get('adversarial', 'N/A')))

    # MT Augmented (Pre-training) Per-Class Metrics
    pre_train_metrics = []
    if pretrain_stats:
        for name in class_names:
            stats = pretrain_stats.get(name, {})
            pre_train_metrics.append((f'Dhard Acc.({name}):', f(stats.get('dhard_acc'))))
            pre_train_metrics.append((f'Dhard_sub({name}):', f(stats.get('dhard_sub_acc'))))
            
    # --- CORRECTED MODIFICATION: Add a DYNAMIC offset ---
    # The offset is the number of classes, to align with the DHard
    # metrics in the 'Post' training column.
    for _ in range(len(class_names)):
        pre_train_metrics.insert(0, ('', ''))
    # --- END CORRECTION ---

    # MT Augmented (Post-training) Per-Class Metrics
    mt_aug_metrics = []
    if mt_aug_best is not None:
        for name in class_names:
            mt_aug_metrics.append((f'Val Acc.({name}):', f(mt_aug_best.get(f'val_acc1_{name}'))))
        for name in class_names:
             mt_aug_metrics.append((f'Dhard Acc.({name}):', f(mt_aug_best.get(f'val_acc1_dhard_{name}'))))
             mt_aug_metrics.append((f'Dhard_sub({name}):', f(mt_aug_best.get(f'val_acc1_dhard_sub_{name}'))))

    # Add Header and the first two summary rows manually
    header = ['Seed','MT Baseline','','Construct Dhard','','DO Baseline','','Mycroft/DUseful','','MT Augmented (Pre)','','MT Augmented (Post)','']
    
    row1 = [
        args.seed, 'Train Acc.:', f(mt_base_best.get('train_acc1')) if mt_base_best is not None else 'N/A',
        '', '',
        'Train Acc.:', f(do_base_best.get('train_acc1')) if do_base_best is not None else 'N/A',
        args.augmentation_technique, '', 
        '', '',
        'Train Acc.:', f(mt_aug_best.get('train_acc1')) if mt_aug_best is not None else 'N/A'
    ]
    rows.append(row1)

    row2 = [
        '', 'Val Acc.:', f(mt_base_best.get('val_acc1_all')) if mt_base_best is not None else 'N/A',
        '', '',
        'Val Acc.:', f(do_base_best.get('val_acc1')) if do_base_best is not None else 'N/A',
        '', '',
        '', '',
        'Val Acc.:', f(mt_aug_best.get('val_acc1_all')) if mt_aug_best is not None else 'N/A'
    ]
    rows.append(row2)

    # Dynamically build the rest of the report
    max_len = max(len(mt_base_metrics), len(dhard_metrics), len(mycroft_metrics), len(pre_train_metrics), len(mt_aug_metrics))

    for i in range(max_len):
        row = [''] * len(header)
        
        if i < len(mt_base_metrics): row[1], row[2] = mt_base_metrics[i]
        if i < len(dhard_metrics): row[3], row[4] = dhard_metrics[i]
        if i < len(mycroft_metrics): row[7], row[8] = mycroft_metrics[i]
        if i < len(pre_train_metrics): row[9], row[10] = pre_train_metrics[i]
        if i < len(mt_aug_metrics): row[11], row[12] = mt_aug_metrics[i]
            
        rows.append(row)

    # --- Consolidate Plots & Write to CSV ---
    print("\n--- Consolidating Plots ---")
    copy_plot_to_reports(str(next(mt_baseline_dir.glob("Metrics/*.png"), "N/A")), reports_dir, f"Seed{args.seed}_MT_Baseline")
    if dhard_stats: copy_plot_to_reports(dhard_stats.get('plot_path'), reports_dir, f"Seed{args.seed}_DHard_Construction")
    copy_plot_to_reports(str(next(do_baseline_dir.glob("Metrics/*.png"), "N/A")), reports_dir, f"Seed{args.seed}_DO_Baseline")
    if retrieval_stats: copy_plot_to_reports(retrieval_stats.get('plot_path'), reports_dir, f"Seed{args.seed}_{args.augmentation_technique}_Retrieval")
    copy_plot_to_reports(str(next(mt_augmented_dir.glob("Metrics/*.png"), "N/A")), reports_dir, f"Seed{args.seed}_MT_Augmented")

    output_file = reports_dir / f"experiment_summary_{args.augmentation_technique}.csv"
    file_exists = output_file.exists()
    print(f"\nWriting final report to {output_file}...")
    with open(output_file, 'a', newline='') as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(header)
        
        for row in rows:
            writer.writerow(row)
        writer.writerow([])
    print(f"SUCCESS: Report generation complete for seed {args.seed}.")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Mycroft Results Aggregator')
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--mycroft_base_dir', type=str, required=True)
    parser.add_argument('--root_hash_config', type=str, required=True)
    parser.add_argument('--mt_baseline_config_file', type=str, required=True)
    parser.add_argument('--do_baseline_config_file', type=str, required=True)
    parser.add_argument('--mt_augmented_config_file', type=str, required=True)
    parser.add_argument('--augmentation_technique', type=str, required=True)
    parser.add_argument('--technique_hash_config', type=str, required=True)
    parser.add_argument('--construct_hash_config', type=str, required=True)
    parser.add_argument('--do_hash_config_unhashed', type=str, required=True)
    parser.add_argument('--do_dataset', type=str, required=True)
    parser.add_argument('--do_config', type=str, required=True)
    parser.add_argument('--thrash_classes', type=str, default="", help="Comma-separated list of thrash classes. If empty, all are used.")
    args = parser.parse_args()
    main(args)