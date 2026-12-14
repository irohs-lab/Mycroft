import argparse
import os
# --- Argument Parsing (from train_dvw.py) ---
parser = argparse.ArgumentParser(description='MT Training')
parser.add_argument('--mycroft_base_dir')
parser.add_argument('--root_hash_config', type=str)
parser.add_argument('--mt_hash_config', type=str)
parser.add_argument('--do_hash_config', type=str)
parser.add_argument('--do_augmented_hash_config', type=str)
parser.add_argument('--do_augmented_construct_hash_config', type=str)
parser.add_argument('--mt_hash_ft_resume_config', type=str)
parser.add_argument('--augmentation_technique', type=str)
parser.add_argument('--arch', metavar='ARCH',)
parser.add_argument('--num_eval_epochs', type=int)
parser.add_argument('--workers', default=4, type=int)
parser.add_argument('--epochs', type=int)
parser.add_argument('--start_epoch', type=int, default=0)
parser.add_argument('--batch_size', type=int)
parser.add_argument('--lr', type=float)
parser.add_argument('--scheduler', type=str)
parser.add_argument('--lr_warmup_epochs', type=int)
parser.add_argument('--lr_warmup_decay', type=float)
parser.add_argument('--lr_min', default=0.0, type=float)
parser.add_argument('--lr_plateau_patience', type=int, default=10, help='Patience for ReduceLROnPlateau scheduler.')
parser.add_argument('--lr_plateau_factor', type=float, default=0.1, help='Factor for ReduceLROnPlateau scheduler.')
parser.add_argument('--lr_plateau_verbose', type=str, default='True', help='Verbosity for ReduceLROnPlateau scheduler.')
parser.add_argument('--optimizer', type=str)
parser.add_argument('--lr_restart_epochs', type=int)
parser.add_argument('--lr_restart_multiplier', type=int)
parser.add_argument('--label_smoothing', type=float)
parser.add_argument("--mixup_alpha",  type=float)
parser.add_argument("--cutmix_alpha", type=float)
parser.add_argument("--random_erasing", type=float)
parser.add_argument("--model_ema", type=str)
parser.add_argument('--weight_decay',  type=float)
parser.add_argument('--print_freq', default=10, type=int)
parser.add_argument('--resume', type=str)
parser.add_argument('--evaluate', dest='evaluate', default=False)
parser.add_argument('--pretrained', type=str, help="Whether to use a pretrained model")
parser.add_argument('--gpu', type=int)
parser.add_argument('--world-size', default=-1, type=int)
parser.add_argument('--rank', default=-1, type=int)
parser.add_argument('--dist_url', default='tcp://someip', type=str)
parser.add_argument('--dist_backend', default='nccl', type=str)
parser.add_argument('--multiprocessing_distributed', action='store_true')
parser.add_argument("--use_v2", default=False, type=bool)
parser.add_argument('--momentum', default=0.9, type=float, metavar='M')
parser.add_argument('--seed', type=int)
parser.add_argument('--freeze_layers', type=str)
parser.add_argument('--num_classes', type=int)
parser.add_argument('--external_augmentation', type=str)
parser.add_argument('--new_classifier', type=str)
parser.add_argument('--test_per_class', type=str)
parser.add_argument('--original_dataset', type=str)
parser.add_argument('--original_config', type=str)
parser.add_argument('--augmented_dataset', type=str)
parser.add_argument('--augmented_config', type=str)
parser.add_argument('--trainer_type', type=str)
parser.add_argument('--finetune', type=str)
parser.add_argument('--replay', type=str, default='True')
parser.add_argument('--load_baseline_ckpt', type=str, default='True')
parser.add_argument('--thrash_classes', type=str, default="", help="Comma-separated list of specific classes to focus on. If empty, all classes are used.")

args = parser.parse_args()
os.environ['CUDA_VISIBLE_DEVICES']=str(args.gpu)
device_id = 0

import random
import time
from enum import Enum
import yaml
import pickle
import numpy as np
import pandas as pd
import torch
import torch.backends.cudnn as cudnn
import torch.nn as nn
import torch.optim
import torch.utils.data
import torchvision.models as models
from torchvision.models import ResNet50_Weights, ViT_B_16_Weights
import torchvision.transforms as transforms
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR, CosineAnnealingWarmRestarts, ReduceLROnPlateau
from utils.dataset import CustomImageDataset
import hashlib
import logging
from utils.configs import dataset_root_paths, dataset_configs
from collections import Counter
from utils.transforms import get_mixup_cutmix
from torch.utils.data.dataloader import default_collate
from utils import utils
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

metrics_log = {
    "epoch": [], "train_loss": [], "train_acc1": [],
    "val_loss_all": [], "val_acc1_all": [],
    "test_loss_all": [], "test_acc1_all": [],
    "val_loss_thrash": [], "val_acc1_thrash": [],
    "test_loss_thrash": [], "test_acc1_thrash": [],
    "val_loss_dhard": [], "val_acc1_dhard": [],
    "val_loss_dhard_sub": [], "val_acc1_dhard_sub": [],
    "learning_rate": [],
    # Specific class metrics will be added dynamically later
}

model_names = sorted(name for name in models.__dict__
    if name.islower() and not name.startswith("__")
    and callable(models.__dict__[name]))

# Handle bash boolean variables
if args.pretrained == "True":
    args.pretrained = True
else:
    args.pretrained = False

if args.freeze_layers == "True":
    args.freeze_layers = True
else:
    args.freeze_layers = False

if args.external_augmentation == "True":
    args.external_augmentation = True
else:
    args.external_augmentation = False


if args.new_classifier == "True":
    args.new_classifier = True
else:
    args.new_classifier = False

if args.test_per_class == "True":
    args.test_per_class = True
else:
    args.test_per_class = False



if args.model_ema == "True":
    args.model_ema = True
else:
    args.model_ema = False



if args.resume == "True":
    args.resume = True
else:
    args.resume = False


if args.finetune == "True":
    args.finetune = True
else:
    args.finetune = False

if args.load_baseline_ckpt == "True":
    args.load_baseline_ckpt = True
else:
    args.load_baseline_ckpt = False

if args.replay == "True":
    args.replay = True
else:
    args.replay = False



best_acc1 = 0

root_config = args.root_hash_config
root_config_hash = (hashlib.md5(root_config.encode('UTF-8')))
mt_config = root_config + "_" + root_config_hash.hexdigest()

# Every file should be created inside this directory
mt_root_directory = os.path.join(args.mycroft_base_dir, mt_config)

# Check trainer type
if args.trainer_type == "MT_Baseline":
    expr_config = args.mt_hash_config
    mt_hash_config = (hashlib.md5(args.mt_hash_config.encode('UTF-8'))).hexdigest()
    args.mt_hash_config = mt_hash_config

elif args.trainer_type == "MT_Augmented":
    expr_config = f"{args.mt_hash_config}_{args.do_hash_config}_{args.do_augmented_construct_hash_config}_{args.do_augmented_hash_config}"
    ### Convert strings to hashes
    do_hash_config = (hashlib.md5(args.do_hash_config.encode('UTF-8')))
    do_hash_config =  do_hash_config.hexdigest()
    args.do_hash_config = do_hash_config

    do_augmented_hash_config = (hashlib.md5(args.do_augmented_hash_config.encode('UTF-8')))
    do_augmented_hash_config =  do_augmented_hash_config.hexdigest()
    args.do_augmented_hash_config = do_augmented_hash_config

    do_augmented_construct_hash_config = (hashlib.md5(args.do_augmented_construct_hash_config.encode('UTF-8')))
    do_augmented_construct_hash_config =  do_augmented_construct_hash_config.hexdigest()
    args.do_augmented_construct_hash_config = do_augmented_construct_hash_config

    mt_hash_config = (hashlib.md5(args.mt_hash_config.encode('UTF-8')))
    mt_hash_config =  mt_hash_config.hexdigest()
    args.mt_hash_config = mt_hash_config

    ###
elif args.trainer_type == "DO":
    do_hash_config = (hashlib.md5(args.do_hash_config.encode('UTF-8')))
    do_hash_config =  do_hash_config.hexdigest()
    args.do_hash_config = do_hash_config


expr_hash = (hashlib.md5(expr_config.encode('UTF-8')))
expr_name = args.trainer_type + "_" + expr_hash.hexdigest()
expr_dir = os.path.join(mt_root_directory, expr_name)


if not os.path.exists(expr_dir):
    os.makedirs(expr_dir)

# Make checkpoints and metrics directory
ckpt_folder = "Checkpoints"
ckpt_dir = os.path.join(expr_dir, ckpt_folder)
metrics_folder = "Metrics"
metrics_dir = os.path.join(expr_dir, metrics_folder)

if not os.path.exists(ckpt_dir):
    os.makedirs(ckpt_dir)
if not os.path.exists(metrics_dir):
    os.makedirs(metrics_dir)


# MT Augmented
if args.external_augmentation:
        # DO_dataset now needs to be a string of hash configs
        augmented_config = f"df_{args.augmented_dataset}_{args.augmented_config}_{do_augmented_construct_hash_config}_{do_augmented_hash_config}_{do_hash_config}.pkl"
        augmented_df_dir = os.path.join(mt_root_directory, args.augmentation_technique)
        augmented_df_path = os.path.join(augmented_df_dir, augmented_config)


# Finetuning a model
if args.trainer_type == 'MT_Augmented':
    # MT's baseline hash for finetuning
    mt_baseline_hash_config = args.mt_hash_ft_resume_config
    mt_baseline_hash_config = (hashlib.md5(mt_baseline_hash_config.encode('UTF-8'))).hexdigest()
    args.mt_hash_ft_resume_config = mt_baseline_hash_config
    mt_baseline_hash_config = "MT_Baseline_" + mt_baseline_hash_config

    # Read MT's baseline checkpoint path
    mt_baseline_path = os.path.join(mt_root_directory, mt_baseline_hash_config)
    ckpt_config = "Checkpoints/model_best.pth.tar"
    mt_baseline_ckpt_path = os.path.join(mt_baseline_path, ckpt_config)

# Create log files
if(args.evaluate):
    logging_path = os.path.join(expr_dir,"test_log.log")
else:
    logging_path = os.path.join(expr_dir,"train_val_log.log")


logging.basicConfig(filename=logging_path,
                    format='%(asctime)s %(message)s',
                    filemode='w')

# Creating an object
logger = logging.getLogger()

# Setting the threshold of logger to DEBUG
logger.setLevel(logging.INFO)

def prepare_dataframe(df, base_path, path_column='img_path'):
    """
    Ensures the image paths in the DataFrame are absolute.
    """
    if path_column not in df.columns:
        logger.warning(f"Path column '{path_column}' not found in DataFrame. Skipping path prep.")
        return df
    if df.empty:
        return df
    # If paths are already absolute, do nothing
    if os.path.isabs(df[path_column].iloc[0]):
        return df
    
    logger.info(f"Prepending base path '{base_path}' to relative paths in column '{path_column}'.")
    df[path_column] = df[path_column].apply(lambda x: os.path.join(base_path, x))
    
    # Sanity check the first path to make sure it exists
    if not os.path.exists(df[path_column].iloc[0]):
        logger.error(f"CRITICAL ERROR: File not found after path join: {df[path_column].iloc[0]}")
    return df

# Initialize class wise dicts
class_stats = {}
class_predictions = {}
class_per_label_predictions = {}
class_masks = {}

# Create and save YAML file
expr_config_dict = {}
all_args = args._get_kwargs()
expr_config_dict = {tup[0]:tup[1] for tup in all_args}
yaml_file = os.path.join(expr_dir, "Config.yaml")
with open(yaml_file, 'w') as yaml_out:
    yaml.dump(expr_config_dict, yaml_out)

def plot_final_results(metrics_df, best_epoch, best_acc1, args, metrics_dir, thrash_classes_list):
    """
    Generates a detailed, THREE-PANEL plot that matches the original format,
    while dynamically handling class names and correctly formatting ALL labels.
    """
    is_augmented = args.trainer_type == 'MT_Augmented'
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(32, 9))
    
    best_row = metrics_df.loc[metrics_df['epoch'] == best_epoch].iloc[0] if best_epoch > 0 and not metrics_df.empty else None
    
    # --- Helper function to format labels ---
    def get_label(base_label, key, format_str):
        if best_row is not None and pd.notna(best_row.get(key)):
            return f"{base_label}: {best_row[key]:{format_str}}"
        return base_label

    # --- Panel 1: Loss vs. Epoch ---
    ax1.plot(metrics_df['epoch'], metrics_df['train_loss'], label=get_label("Train Loss", "train_loss", ".4f"), color='skyblue', linestyle='-')
    ax1.plot(metrics_df['epoch'], metrics_df['val_loss_all'], label=get_label("Val Loss (All)", "val_loss_all", ".4f"), color='blue', linestyle='-')

    # --- Panel 2: Accuracy vs. Epoch ---
    ax2.plot(metrics_df['epoch'], metrics_df['train_acc1'], label=get_label("Train Acc (All)", "train_acc1", ".2f"), color='skyblue', linestyle='-')
    ax2.plot(metrics_df['epoch'], metrics_df['val_acc1_all'], label=get_label("Val Acc (All)", "val_acc1_all", ".2f"), color='blue', linewidth=2)
    
    # --- Panel 3: Learning Rate vs. Epoch ---
    ax3.plot(metrics_df['epoch'], metrics_df['learning_rate'], label=get_label("Learning Rate", "learning_rate", ".1e"), color='gray')

    # --- Dynamic Per-Class and D_hard Plotting ---
    colors = ['#2F855A', '#6B46C1', '#D69E2E', '#5A67D8'] # Green, Purple, Yellow, Indigo
    line_styles = ['--', '-.', ':', '--']
    
    for i, name in enumerate(thrash_classes_list):
        color = colors[i % len(colors)]
        style = line_styles[i % len(line_styles)]
        
        # Plot per-class validation loss on the LOSS plot (ax1)
        loss_key = f'val_loss_{name}'
        if loss_key in metrics_df.columns and not metrics_df[loss_key].isnull().all():
            label_text = get_label(f"Val Loss ({name.title()})", loss_key, ".4f")
            ax1.plot(metrics_df['epoch'], metrics_df[loss_key], label=label_text, color=color, linestyle=style)
            
        # Plot per-class validation accuracy on the ACCURACY plot (ax2)
        acc_key = f'val_acc1_{name}'
        if acc_key in metrics_df.columns and not metrics_df[acc_key].isnull().all():
            label_text = get_label(f"Val Acc ({name.title()})", acc_key, ".2f")
            ax2.plot(metrics_df['epoch'], metrics_df[acc_key], label=label_text, color=color, linestyle=style)
            
        # Plot D_hard and D_hard_sub if augmented
        if is_augmented:
            dhard_acc_key = f'val_acc1_dhard_{name}'
            if dhard_acc_key in metrics_df.columns and not metrics_df[dhard_acc_key].isnull().all():
                label_text = get_label(f"D_hard Acc ({name.title()})", dhard_acc_key, ".2f")
                ax2.plot(metrics_df['epoch'], metrics_df[dhard_acc_key], label=label_text, color=color, linestyle=':')
            
            dhard_sub_acc_key = f'val_acc1_dhard_sub_{name}'
            if dhard_sub_acc_key in metrics_df.columns and not metrics_df[dhard_sub_acc_key].isnull().all():
                label_text = get_label(f"D_hard_sub Acc ({name.title()})", dhard_sub_acc_key, ".2f")
                ax2.plot(metrics_df['epoch'], metrics_df[dhard_sub_acc_key], label=label_text, color=color, linestyle='-.')

    # --- Titles and Labels (to match original) ---
    ax1.set(title='Loss vs. Epoch', xlabel='Epoch', ylabel='Loss')
    ax2.set(title=f'{args.trainer_type.replace("_", " ")} Accuracy (Best Epoch: {best_epoch})', xlabel='Epoch', ylabel='Accuracy (%)')
    ax3.set(title=f'Learning Rate Schedule (Optimizer: {args.optimizer})', xlabel='Epoch', ylabel='LR')

    # --- Add Best Marker and Vertical Line ---
    if best_epoch > 0:
        ax2.plot(best_epoch, best_acc1, marker='*', markersize=15, color='gold', zorder=10, label=f'Best Val Acc: {best_acc1:.2f}%')
        for ax in [ax1, ax2, ax3]:
            ax.axvline(x=best_epoch, color='black', linestyle='--', linewidth=1.5, alpha=0.7)

    # --- Legends and Grid ---
    for ax in [ax1, ax2, ax3]:
        ax.legend(loc='best', fontsize='small')
        ax.grid(True, linestyle=':', alpha=0.6)

    # --- Final ---
    fig.suptitle(f"{args.trainer_type.replace('_', ' ')} - {args.original_dataset} ({args.arch}) - Seed {args.seed}", fontsize=16)
    fig.tight_layout(rect=[0, 0.03, 1, 0.95])
    
    plot_name = f"{args.trainer_type}_train_val_plot.png"
    plot_path = os.path.join(metrics_dir, plot_name)
    plt.savefig(plot_path, dpi=150)
    plt.close(fig)
    logger.critical(f"Successfully saved final plot to {plot_path}")
    
def main():
    if args.seed is not None:
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        cudnn.deterministic = True
        cudnn.benchmark = False
        np.random.seed(args.seed)

    if args.dist_url == "env://" and args.world_size == -1:
        args.world_size = int(os.environ["WORLD_SIZE"])

    args.distributed = args.world_size > 1 or args.multiprocessing_distributed
    if torch.cuda.is_available():
        ngpus_per_node = torch.cuda.device_count()
    else:
        ngpus_per_node = 1
    if args.multiprocessing_distributed:
        args.world_size = ngpus_per_node * args.world_size
        mp.spawn(main_worker, nprocs=ngpus_per_node, args=(ngpus_per_node, args))
    else:
        main_worker(args.gpu, ngpus_per_node, args)

def main_worker(gpu, ngpus_per_node, args):
    global best_acc1
    best_epoch = 0
    args.gpu = gpu
    best_val_acc_all, best_val_acc_thrash = 0.0, 0.0

    if args.gpu is not None:
        logger.critical(f"Use GPU: {args.gpu} for training")

    if args.distributed:
        if args.dist_url == "env://" and args.rank == -1:
            args.rank = int(os.environ["RANK"])
        if args.multiprocessing_distributed:
            args.rank = args.rank * ngpus_per_node + gpu
        dist.init_process_group(backend=args.dist_backend, init_method=args.dist_url,
                                world_size=args.world_size, rank=args.rank)

    # create model
    # First, get the number of classes from the original training data
    # We do a quick load here just for this purpose before the main data loading section
    temp_train_path = os.path.join(dataset_root_paths[args.original_dataset], dataset_configs[args.original_dataset]['train'][args.original_config])
    df_temp_train = pd.read_pickle(temp_train_path)
    class_name_map = dict(zip(df_temp_train['label'], df_temp_train['class']))
    args.num_classes = len(df_temp_train['label'].unique())
    logger.critical(f"Class mapping created: {class_name_map}")
    logger.critical(f"Found {args.num_classes} classes.")
    del df_temp_train # free memory

    if args.pretrained:
        logger.critical(f"=> using pre-trained model {args.arch}")
        if args.arch == 'resnet50':
            model = models.__dict__[args.arch](weights=ResNet50_Weights.IMAGENET1K_V2)
            if args.new_classifier:
                model.fc = nn.Linear(in_features=2048, out_features=args.num_classes, bias=True)
        elif args.arch == 'vit_b_16':
            model = models.__dict__[args.arch](weights=ViT_B_16_Weights.IMAGENET1K_V1)
            if args.new_classifier:
                model.heads.head = nn.Linear(in_features=768, out_features=args.num_classes, bias=True)
    else:
        logger.critical(f"=> creating model {args.arch}")
        model = models.__dict__[args.arch]()
        if args.new_classifier:
            if args.arch == 'resnet50':
                model.fc = nn.Linear(in_features=2048, out_features=args.num_classes, bias=True)
            elif args.arch == 'vit_b_16':
                model.heads.head = nn.Linear(in_features=768, out_features=args.num_classes, bias=True)

    if args.freeze_layers:
        for param in model.parameters():
            param.requires_grad = False
        if args.arch == 'resnet50':
            model.fc.weight.requires_grad = True
            model.fc.bias.requires_grad = True
        elif args.arch == 'vit_b_16':
            model.heads.head.weight.requires_grad = True
            model.heads.head.bias.requires_grad = True

    if not torch.cuda.is_available() and not torch.backends.mps.is_available():
        logger.critical('using CPU, this will be slow')
    elif args.distributed:
        if torch.cuda.is_available():
            if args.gpu is not None:
                model.cuda(args.gpu)
                args.batch_size = int(args.batch_size / ngpus_per_node)
                args.workers = int((args.workers + ngpus_per_node - 1) / ngpus_per_node)
                model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu])
            else:
                model.cuda()
                model = torch.nn.parallel.DistributedDataParallel(model)
    elif args.gpu is not None and torch.cuda.is_available():
        model = model.cuda(device_id)
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
        model = model.to(device)
    else:
        if args.arch.startswith('alexnet') or args.arch.startswith('vgg'):
            model.features = torch.nn.DataParallel(model.features)
            model.cuda()
        else:
            model = torch.nn.DataParallel(model).cuda()

    if torch.cuda.is_available():
        if args.gpu:
            device = torch.device('cuda:{}'.format(device_id))
        else:
            device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing).to(device)
   
    if args.optimizer == 'SGD':
        logger.critical("Using SGD optimizer for fine-tuning.")
        optimizer = torch.optim.SGD(model.parameters(), args.lr,
                                        momentum=args.momentum,
                                        weight_decay=args.weight_decay)
    elif args.optimizer == 'AdamW':
        logger.critical("Using AdamW optimizer for fine-tuning.")
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
   
    if args.scheduler == 'WarmupCosine':
        logger.critical(f"Using SequentialLR with Linear Warmup ({args.lr_warmup_epochs} epochs) and CosineAnnealingLR.")
        assert args.epochs > args.lr_warmup_epochs, "Total epochs must be > warmup epochs for WarmupCosine scheduler."
        main_scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs - args.lr_warmup_epochs, eta_min=args.lr_min)
        if args.lr_warmup_epochs > 0:
            warmup_scheduler = LinearLR(optimizer, start_factor=args.lr_warmup_decay, total_iters=args.lr_warmup_epochs)
            scheduler = SequentialLR(optimizer, schedulers=[warmup_scheduler, main_scheduler], milestones=[args.lr_warmup_epochs])
        else:
            scheduler = main_scheduler
    elif args.scheduler == 'CosineAnnealingWarmRestarts':
        logger.critical(f"Using CosineAnnealingWarmRestarts scheduler with T_0={args.lr_restart_epochs}, T_mult={args.lr_restart_multiplier}")
        scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=args.lr_restart_epochs, T_mult=args.lr_restart_multiplier, eta_min=args.lr_min)
    
    elif args.scheduler == 'ReduceLROnPlateau':
        logger.critical(f"Using ReduceLROnPlateau scheduler with patience={args.lr_plateau_patience} and factor={args.lr_plateau_factor}")
        # scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=args.lr_plateau_factor, patience=args.lr_plateau_patience, verbose=args.lr_plateau_verbose)
        scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=args.lr_plateau_factor, patience=args.lr_plateau_patience)
    else:
        raise ValueError(f"Unknown scheduler type: '{args.scheduler}'. Please choose 'WarmRestarts', 'WarmupCosine', or 'ReduceLROnPlateau'.")

    if args.resume:
        if os.path.isfile(args.resume):
            print("=> loading checkpoint '{}'".format(args.resume))
            if args.gpu is None:
                checkpoint = torch.load(args.resume)
            elif torch.cuda.is_available():
                loc = 'cuda:{}'.format(args.gpu)
                checkpoint = torch.load(args.resume, map_location=loc)
            args.start_epoch = checkpoint['epoch']
            best_acc1 = checkpoint['best_acc1']
            if args.gpu is not None:
                best_acc1 = torch.tensor(best_acc1).to(device_id)
            model.load_state_dict(checkpoint['state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer'])
            scheduler.load_state_dict(checkpoint['scheduler'])
            logger.critical(f"=> loaded checkpoint '{args.resume}' (epoch {args.start_epoch})")
        else:
            logger.critical(f"=> no checkpoint found at '{args.resume}'")
    elif args.finetune or args.trainer_type == "MT_Augmented":
        if args.load_baseline_ckpt:
            if os.path.isfile(mt_baseline_ckpt_path):
                print("=> loading checkpoint '{}'".format(mt_baseline_ckpt_path))
                if args.gpu is None:
                    checkpoint = torch.load(mt_baseline_ckpt_path)
                elif torch.cuda.is_available():
                    loc = 'cuda:{}'.format(device_id)
                    checkpoint = torch.load(mt_baseline_ckpt_path, map_location=loc)
                args.start_epoch = 0
                best_acc1 = 0
                model.load_state_dict(checkpoint['state_dict'])
                logger.critical(f"=> loaded checkpoint '{mt_baseline_ckpt_path}')")
            else:
                logger.critical(f"=> no checkpoint found at '{mt_baseline_ckpt_path}'")
        else:
            logger.critical("=> Skipping baseline checkpoint load as per --load_baseline_ckpt=false. Using ImageNet weights.")

    logger.critical("--- Loading and preparing datasets ---")
    original_dataset_path = dataset_root_paths[args.original_dataset]

    # Load and prepare TRAINING data
    original_train_config = dataset_configs[args.original_dataset]['train'][args.original_config]
    original_train_path = os.path.join(original_dataset_path, original_train_config)
    df_original_train = pd.read_pickle(original_train_path)
    df_original_train = prepare_dataframe(df_original_train, original_dataset_path, path_column='img_path')

    if args.external_augmentation:
        logger.info(f"Loading augmented data from: {augmented_df_path}")
        df_augmented_train = pd.read_pickle(augmented_df_path)
        df_augmented_train = prepare_dataframe(df_augmented_train, original_dataset_path, path_column='img_path')
        df_train = pd.concat([df_original_train, df_augmented_train])
    else:
        df_train = df_original_train
    
    logger.info(f"Total training samples: {len(df_train)}")

    # Load and prepare VALIDATION and TEST data
    if args.trainer_type != "DO":
        # For MT trainers, val and test sets are split and stored in the experiment directory
        datasets_dir = os.path.join(mt_root_directory, "Datasets")
        original_val_config = dataset_configs[args.original_dataset]['val'][args.original_config]
        
        val_path = os.path.join(datasets_dir, original_val_config.replace(".pkl", "_val.pkl"))
        test_path = os.path.join(datasets_dir, original_val_config.replace(".pkl", "_test.pkl"))
        
        logger.info(f"Loading MT validation set from: {val_path}")
        df_val = pd.read_pickle(val_path)
        df_val = prepare_dataframe(df_val, original_dataset_path, path_column='img_path')
        
        logger.info(f"Loading MT test set from: {test_path}")
        df_test = pd.read_pickle(test_path)
        df_test = prepare_dataframe(df_test, original_dataset_path, path_column='img_path')
    else:
        # For DO trainer, use the original validation set for both validation and testing
        original_val_config = dataset_configs[args.original_dataset]['val'][args.original_config]
        val_path = os.path.join(original_dataset_path, original_val_config)

        logger.info(f"Loading DO validation/test set from: {val_path}")
        df_val = pd.read_pickle(val_path)
        df_val = prepare_dataframe(df_val, original_dataset_path, path_column='img_path')
        df_test = df_val
    
    logger.info(f"Total validation samples: {len(df_val)}")
    logger.info(f"Total test samples: {len(df_test)}")

    if args.thrash_classes:
        thrash_classes_list = args.thrash_classes.split(',')
        logger.info(f"Focusing on specified thrash classes: {thrash_classes_list}")
    else:
        thrash_classes_list = sorted(df_original_train['class'].unique().tolist())
        logger.info(f"No thrash classes specified. Focusing on ALL dataset classes: {thrash_classes_list}")

    # Dynamically add keys to metrics_log
    for name in thrash_classes_list:
        metrics_log[f'val_loss_{name}'] = []
        metrics_log[f'val_acc1_{name}'] = []
        if args.trainer_type == 'MT_Augmented':
            metrics_log[f'val_loss_dhard_{name}'] = []
            metrics_log[f'val_acc1_dhard_{name}'] = []
            metrics_log[f'val_loss_dhard_sub_{name}'] = []
            metrics_log[f'val_acc1_dhard_sub_{name}'] = []

    # Update the dataframe creation to use the new list
    df_thrash_val = df_val[df_val['class'].isin(thrash_classes_list)]
    df_thrash_test = df_test[df_test['class'].isin(thrash_classes_list)]
    

    # Load and prepare MT_Augmented specific dataframes
    if args.trainer_type == "MT_Augmented":
        datasets_dir = os.path.join(mt_root_directory, "Datasets")
        val_config = dataset_configs[args.original_dataset]['val'][args.original_config]
        
        dhard_config = val_config.replace(".pkl", f"_val_empirical_{args.mt_hash_ft_resume_config}.pkl")
        dhard_path = os.path.join(datasets_dir, dhard_config)
        logger.info(f"Loading D_hard from: {dhard_path}")
        df_dhard = pd.read_pickle(dhard_path)
        df_dhard = prepare_dataframe(df_dhard, original_dataset_path, path_column='img_path')
        
        dhard_sub_config = val_config.replace(".pkl", f"_val_sub_empirical_{args.mt_hash_ft_resume_config}.pkl")
        dhard_sub_path = os.path.join(datasets_dir, dhard_sub_config)
        logger.info(f"Loading D_hard_sub from: {dhard_sub_path}")
        df_dhard_sub = pd.read_pickle(dhard_sub_path)
        df_dhard_sub = prepare_dataframe(df_dhard_sub, original_dataset_path, path_column='img_path')
        
        logger.info(f"D_hard samples: {len(df_dhard)}")
        logger.info(f"D_hard_sub samples: {len(df_dhard_sub)}")
    
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                    std=[0.229, 0.224, 0.225])

    if args.arch == 'resnet50':
        train_dataset = CustomImageDataset(df_train, transform=transforms.Compose([
            transforms.ToPILImage(),
            transforms.RandomResizedCrop(224, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            normalize,
        ]))
        val_dataset = CustomImageDataset(df_val, transform=transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize(256, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            normalize,
        ]))
        test_dataset = CustomImageDataset(df_test, transform=transforms.Compose([
                transforms.ToPILImage(),
                transforms.Resize(256, interpolation=transforms.InterpolationMode.BILINEAR),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                normalize,
            ]))
        thrash_test_dataset = CustomImageDataset(df_thrash_test, transform=transforms.Compose([
                transforms.ToPILImage(),
                transforms.Resize(256, interpolation=transforms.InterpolationMode.BILINEAR),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                normalize,
            ]))
        thrash_val_dataset = CustomImageDataset(df_thrash_val, transform=transforms.Compose([
                transforms.ToPILImage(),
                transforms.Resize(256, interpolation=transforms.InterpolationMode.BILINEAR),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                normalize,
            ]))

        if args.trainer_type == "MT_Augmented":
            df_dhard_dataset = CustomImageDataset(df_dhard, transform=transforms.Compose([
                    transforms.ToPILImage(),
                    transforms.Resize(256, interpolation=transforms.InterpolationMode.BILINEAR),
                    transforms.CenterCrop(224),
                    transforms.ToTensor(),
                    normalize,
                ]))

            df_dhard_sub_dataset = CustomImageDataset(df_dhard_sub, transform=transforms.Compose([
                    transforms.ToPILImage(),
                    transforms.Resize(256, interpolation=transforms.InterpolationMode.BILINEAR),
                    transforms.CenterCrop(224),
                    transforms.ToTensor(),
                    normalize,
                ]))
    elif args.arch == 'vit_b_16':
        train_dataset = CustomImageDataset(df_train, transform=transforms.Compose([
                transforms.ToPILImage(),
                transforms.RandomResizedCrop(224, scale=(0.08, 1.0), ratio=(3.0/4.0, 4.0/3.0)),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                normalize,
            ]))
        val_dataset = CustomImageDataset(df_val, transform=transforms.Compose([
                transforms.ToPILImage(),
                transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                normalize,
            ]))
        test_dataset = CustomImageDataset(df_test, transform=transforms.Compose([
                transforms.ToPILImage(),
                transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                normalize,
            ]))
        thrash_test_dataset = CustomImageDataset(df_thrash_test, transform=transforms.Compose([
                transforms.ToPILImage(),
                transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                normalize,
            ]))
        thrash_val_dataset = CustomImageDataset(df_thrash_val, transform=transforms.Compose([
                transforms.ToPILImage(),
                transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                normalize,
            ]))

        if args.trainer_type == "MT_Augmented":
            df_dhard_dataset = CustomImageDataset(df_dhard, transform=transforms.Compose([
                    transforms.ToPILImage(),
                    transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
                    transforms.CenterCrop(224),
                    transforms.ToTensor(),
                    normalize,
                ]))
            df_dhard_sub_dataset = CustomImageDataset(df_dhard_sub, transform=transforms.Compose([
                    transforms.ToPILImage(),
                    transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
                    transforms.CenterCrop(224),
                    transforms.ToTensor(),
                    normalize,
                ]))
            
    if args.distributed:
        train_sampler = torch.utils.data.distributed.DistributedSampler(train_dataset)
        val_sampler = torch.utils.data.distributed.DistributedSampler(val_dataset, shuffle=False, drop_last=True)
        test_sampler = torch.utils.data.distributed.DistributedSampler(test_dataset, shuffle=False, drop_last=True)
    else:
        train_sampler = None
        val_sampler = None
        test_sampler = None

    num_classes = args.num_classes
    mixup_cutmix = get_mixup_cutmix(
        mixup_alpha=args.mixup_alpha, cutmix_alpha=args.cutmix_alpha, num_categories=num_classes, use_v2=args.use_v2
    )
    if mixup_cutmix is not None:
        def collate_fn(batch):
            return mixup_cutmix(*default_collate(batch))
    else:
        collate_fn = default_collate

    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=(train_sampler is None),
        num_workers=args.workers, pin_memory=True, sampler=train_sampler, collate_fn=collate_fn)

    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=True, sampler=val_sampler)

    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=True, sampler=test_sampler)

    thrash_test_loader = torch.utils.data.DataLoader(
        thrash_test_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=True) # No sampler needed if not distributed

    thrash_val_loader = torch.utils.data.DataLoader(
        thrash_val_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=True) # No sampler needed if not distributed

    if args.trainer_type == "MT_Augmented":
            df_dhard_loader = torch.utils.data.DataLoader(
            df_dhard_dataset, batch_size=args.batch_size, shuffle=False,
            num_workers=args.workers, pin_memory=True)

            df_dhard_sub_loader = torch.utils.data.DataLoader(
            df_dhard_sub_dataset, batch_size=args.batch_size, shuffle=False,
            num_workers=args.workers, pin_memory=True)


    logger.critical("=====================================================================================================================================")
    if args.trainer_type == "MT_Baseline":
        logger.critical("Pre training stats")
        class_stats_epoch, class_predictions_epoch, class_per_label_predictions_epoch, class_masks_epoch = get_sample_stats_classwise(df_thrash_val, model, criterion, args, class_name_map)
        key = f"pre_training_val"
        class_stats[key] = class_stats_epoch
        class_predictions[key] = class_predictions_epoch
        class_per_label_predictions[key] = class_per_label_predictions_epoch
        class_masks[key] = class_masks_epoch
    elif args.trainer_type == "MT_Augmented":
        logger.critical("Pre training stats df_dhard")
        class_stats_epoch, _, _, _ = get_sample_stats_classwise(df_dhard, model, criterion, args, class_name_map)
        key = f"pre_training_dhard"
        class_stats[key] = class_stats_epoch

        logger.critical("Pre training stats df_dhard_sub")
        class_stats_epoch, _, _, _ = get_sample_stats_classwise(df_dhard_sub, model, criterion, args, class_name_map)
        key = f"pre_training_dhard_sub"
        class_stats[key] = class_stats_epoch
    logger.critical("=====================================================================================================================================")

    for epoch in range(args.start_epoch, args.epochs):
        if args.distributed:
            train_sampler.set_epoch(epoch)

        train_loss, train_acc1, _ = train(train_loader, model, criterion, optimizer, epoch, device, args)
        val_loss_all, val_acc1_all, _ = evaluate(val_loader, model, criterion, device, args)

        test_loss_all, test_acc1_all = np.nan, np.nan
        val_loss_thrash, val_acc1_thrash = np.nan, np.nan
        test_loss_thrash, test_acc1_thrash = np.nan, np.nan
        val_loss_dhard, val_acc1_dhard = np.nan, np.nan
        val_loss_dhard_sub, val_acc1_dhard_sub = np.nan, np.nan

        if ((epoch + 1) % args.num_eval_epochs) == 0:
            logger.critical(f"--- Detailed evaluation for Epoch {epoch+1} ---")
            
            logger.critical("Evaluating on FULL test set...")
            test_loss_all, test_acc1_all, _ = evaluate(test_loader, model, criterion, device, args)
            
            logger.critical("Evaluating on VAL set (thrash classes)...")
            val_loss_thrash, val_acc1_thrash, _ = evaluate(thrash_val_loader, model, criterion, device, args)
            
            logger.critical("Evaluating on TEST set (thrash classes)...")
            test_loss_thrash, test_acc1_thrash, _ = evaluate(thrash_test_loader, model, criterion, device, args)

            # Define validation transform for per-class evaluation
            if args.arch == 'resnet50': 
                val_transform = transforms.Compose([
                    transforms.ToPILImage(),
                    transforms.Resize(256, interpolation=transforms.InterpolationMode.BILINEAR),
                    transforms.CenterCrop(224),
                    transforms.ToTensor(),
                    normalize,
                ])
            elif args.arch == 'vit_b_16':
                val_transform = transforms.Compose([
                    transforms.ToPILImage(),
                    transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
                    transforms.CenterCrop(224),
                    transforms.ToTensor(),
                    normalize,
                ])
            
            for class_name in thrash_classes_list:
                df_class = df_thrash_val[df_thrash_val['class'] == class_name]
                if not df_class.empty:
                    class_loader = torch.utils.data.DataLoader(CustomImageDataset(df_class, transform=val_transform), batch_size=args.batch_size)
                    loss, acc, _ = evaluate(class_loader, model, criterion, device, args)
                    # Use f-string to dynamically set the key
                    metrics_log[f'val_loss_{class_name}'].append(loss)
                    metrics_log[f'val_acc1_{class_name}'].append(acc)
                else:
                    # Append NaN if class is not present
                    metrics_log[f'val_loss_{class_name}'].append(np.nan)
                    metrics_log[f'val_acc1_{class_name}'].append(np.nan)

            if args.trainer_type == "MT_Baseline":
                logger.critical("================== Per-Class VAL STATS ==================")
                class_stats_epoch, _, _, _ = get_sample_stats_classwise(df_thrash_val, model, criterion, args, class_name_map)
                class_stats[f"{epoch}_val"] = class_stats_epoch
            elif args.trainer_type == "MT_Augmented":
                logger.critical("Evaluating on D_hard set...")
                val_loss_dhard, val_acc1_dhard, _ = evaluate(df_dhard_loader, model, criterion, device, args)
                
                logger.critical("Evaluating on D_hard_sub set...")
                val_loss_dhard_sub, val_acc1_dhard_sub, _ = evaluate(df_dhard_sub_loader, model, criterion, device, args)
                
                for class_name in thrash_classes_list:
                    # D_hard breakdown
                    df_dhard_class = df_dhard[df_dhard['class'] == class_name]
                    if not df_dhard_class.empty:
                        loss, acc, _ = evaluate(torch.utils.data.DataLoader(CustomImageDataset(df_dhard_class, val_transform), batch_size=args.batch_size), model, criterion, device, args)
                        metrics_log[f'val_loss_dhard_{class_name}'].append(loss)
                        metrics_log[f'val_acc1_dhard_{class_name}'].append(acc)
                    else:
                        metrics_log[f'val_loss_dhard_{class_name}'].append(np.nan)
                        metrics_log[f'val_acc1_dhard_{class_name}'].append(np.nan)
                    
                    # D_hard_sub breakdown
                    df_dhard_sub_class = df_dhard_sub[df_dhard_sub['class'] == class_name]
                    if not df_dhard_sub_class.empty:
                        loss, acc, _ = evaluate(torch.utils.data.DataLoader(CustomImageDataset(df_dhard_sub_class, val_transform), batch_size=args.batch_size), model, criterion, device, args)
                        metrics_log[f'val_loss_dhard_sub_{class_name}'].append(loss)
                        metrics_log[f'val_acc1_dhard_sub_{class_name}'].append(acc)
                    else:
                        metrics_log[f'val_loss_dhard_sub_{class_name}'].append(np.nan)
                        metrics_log[f'val_acc1_dhard_sub_{class_name}'].append(np.nan)

                logger.critical("================== Per-Class VAL STATS ==================")
                class_stats_epoch, _, _, _ = get_sample_stats_classwise(df_thrash_val, model, criterion, args, class_name_map)
                class_stats[f"{epoch}_val"] = class_stats_epoch

                logger.critical("================== Per-Class D_HARD STATS ==================")
                class_stats_epoch, _, _, _ = get_sample_stats_classwise(df_dhard, model, criterion, args, class_name_map)
                class_stats[f"{epoch}_dhard"] = class_stats_epoch
                
                logger.critical("================== Per-Class D_HARD_SUB STATS ==================")
                class_stats_epoch, _, _, _ = get_sample_stats_classwise(df_dhard_sub, model, criterion, args, class_name_map)
                class_stats[f"{epoch}_dhard_sub"] = class_stats_epoch
            
            is_best = False
            if args.trainer_type == "MT_Baseline":
                if val_acc1_all > best_acc1:
                    is_best, best_acc1, best_epoch = True, val_acc1_all, epoch + 1
                    logger.critical(f"New best model based on val_acc1_all: {best_acc1:.2f}%")
            elif args.trainer_type == "MT_Augmented":
                logger.critical(f"Checking for best model: Current (All: {val_acc1_all:.2f}%, Thrash: {val_acc1_thrash:.2f}%) vs Best (All: {best_val_acc_all:.2f}%, Thrash: {best_val_acc_thrash:.2f}%)")
                improves_all = (val_acc1_all > best_val_acc_all) and (val_acc1_thrash >= best_val_acc_thrash)
                improves_thrash = (val_acc1_thrash > best_val_acc_thrash) and (val_acc1_all >= best_val_acc_all)
                if improves_all or improves_thrash:
                    is_best, best_epoch = True, epoch + 1
                    best_val_acc_all = max(val_acc1_all, best_val_acc_all)
                    best_val_acc_thrash = max(val_acc1_thrash, best_val_acc_thrash)
                    best_acc1 = best_val_acc_all # Use all_acc for the single metric plot
                    logger.critical(f"Found new best model. Updated best scores.")
            else: # Default for DO, etc.
                if val_acc1_all > best_acc1:
                    is_best, best_acc1, best_epoch = True, val_acc1_all, epoch + 1
                    logger.critical(f"New best model based on val_acc1_all: {best_acc1:.2f}%")

            state_to_save = {'epoch': epoch + 1, 'arch': args.arch, 'state_dict': model.state_dict(), 'optimizer' : optimizer.state_dict(), 'scheduler' : scheduler.state_dict()}
            if args.trainer_type == "MT_Augmented":
                state_to_save.update({'best_val_acc_all': best_val_acc_all, 'best_val_acc_thrash': best_val_acc_thrash})
            else:
                state_to_save['best_acc1'] = best_acc1
            
            save_checkpoint(args, state_to_save, epoch, is_best)
        
        # scheduler.step()
        if args.scheduler == 'ReduceLROnPlateau':
            # This scheduler needs the validation loss to make a decision
            scheduler.step(val_loss_all)
        else:
            # Other schedulers step based on the epoch number
            scheduler.step()

        current_lr = optimizer.param_groups[0]['lr']
        logger.critical(f"Epoch {epoch + 1}: Learning Rate = {current_lr}")
        
        # Append the main metrics for the current epoch
        metrics_log["epoch"].append(epoch + 1)
        metrics_log["train_loss"].append(train_loss)
        metrics_log["train_acc1"].append(train_acc1)
        metrics_log["val_loss_all"].append(val_loss_all)
        metrics_log["val_acc1_all"].append(val_acc1_all)
        metrics_log["learning_rate"].append(current_lr)
        metrics_log["test_loss_all"].append(test_loss_all)
        metrics_log["test_acc1_all"].append(test_acc1_all)
        metrics_log["val_loss_thrash"].append(val_loss_thrash)
        metrics_log["val_acc1_thrash"].append(val_acc1_thrash)
        metrics_log["test_loss_thrash"].append(test_loss_thrash)
        metrics_log["test_acc1_thrash"].append(test_acc1_thrash)
        metrics_log["val_loss_dhard"].append(val_loss_dhard)
        metrics_log["val_acc1_dhard"].append(val_acc1_dhard)
        metrics_log["val_loss_dhard_sub"].append(val_loss_dhard_sub)
        metrics_log["val_acc1_dhard_sub"].append(val_acc1_dhard_sub)

        # The per-class metrics were already appended in their respective loops.
        # This ensures all lists have the same length before creating the DataFrame.
        max_len = len(metrics_log['epoch'])
        for key in metrics_log.keys():
            while len(metrics_log[key]) < max_len:
                metrics_log[key].append(np.nan)

    metrics_df = pd.DataFrame(metrics_log)
    metrics_df.to_csv(os.path.join(metrics_dir, "train_val_metrics_detailed.csv"), index=False)
    # plot_final_results(metrics_df, best_epoch, best_acc1, args, metrics_dir)
    plot_final_results(metrics_df, best_epoch, best_acc1, args, metrics_dir, thrash_classes_list)

    best_ckpt_path = os.path.join(ckpt_dir, "model_best.pth.tar")
    logger.critical(f"--- Final Testing using Best Checkpoint: {best_ckpt_path} ---")
    if os.path.isfile(best_ckpt_path):
        if args.gpu is None:
            checkpoint = torch.load(best_ckpt_path)
        elif torch.cuda.is_available():
            loc = 'cuda:{}'.format(device_id)
            checkpoint = torch.load(best_ckpt_path, map_location=loc)
        
        model.load_state_dict(checkpoint['state_dict'])
        logger.critical(f"=> loaded best checkpoint (epoch {checkpoint['epoch']})")
    else:
        logger.critical("=> WARNING: No model_best.pth.tar found. Using final model state for testing.")

    logger.critical("Final validation on benign...")
    validate(val_loader, model, criterion, args)

    test_loss, test_acc1, test_acc5 = evaluate(test_loader, model, criterion, device, args)
    with open(os.path.join(metrics_dir, "test_results.txt"), "w") as f:
        f.write(f"Test Top-1 Accuracy: {test_acc1:.2f}\n")
        f.write(f"Test Top-5 Accuracy: {test_acc5:.2f}\n")
        f.write(f"Test Loss: {test_loss:.4f}\n")

    logger.critical("--- Starting final per-class analysis ---")
    if args.test_per_class:
            logger.critical("Analyzing validation set with best model to identify D_hard...")
            class_stats_epoch, class_predictions_epoch, class_per_label_predictions_epoch, class_masks_epoch = get_sample_stats_classwise(df_val, model, criterion, args, class_name_map)
            class_stats['best'] = class_stats_epoch
            class_predictions['best'] = class_predictions_epoch
            class_per_label_predictions['best'] = class_per_label_predictions_epoch
            class_masks['best'] = class_masks_epoch
            
            if args.trainer_type == "MT_Baseline":
                logger.critical("Analyzing THRASH TEST set with best model...")
                class_stats_epoch, _, _, _ = get_sample_stats_classwise(df_thrash_test, model, criterion, args, class_name_map)
                class_stats["val_best"] = class_stats_epoch
            elif args.trainer_type == "MT_Augmented":
                logger.critical("Analyzing THRASH TEST set with best model...")
                class_stats_epoch, _, _, _ = get_sample_stats_classwise(df_thrash_test, model, criterion, args, class_name_map)
                class_stats["val_best"] = class_stats_epoch
                logger.critical("Analyzing DHARD set with best model...")
                class_stats_epoch, _, _, _ = get_sample_stats_classwise(df_dhard, model, criterion, args, class_name_map)
                class_stats["dhard_best"] = class_stats_epoch
                logger.critical("Analyzing DHARD_SUB set with best model...")
                class_stats_epoch, _, _, _ = get_sample_stats_classwise(df_dhard_sub, model, criterion, args, class_name_map)
                class_stats["dhard_sub_best"] = class_stats_epoch

    agg_class_stats = {
        'accuracy': class_stats,
        'predictions': class_predictions,
        'prediction_masks': class_masks,
        'predicted_labels': class_per_label_predictions
    }
    agg_class_stats_out_path = os.path.join(metrics_dir, "agg_class_stats.pkl")
    with open(agg_class_stats_out_path, 'wb') as o_file:
        pickle.dump(agg_class_stats, o_file)

def train(train_loader, model, criterion, optimizer, epoch, device, args):
    batch_time = AverageMeter('Time', ':6.3f')
    data_time = AverageMeter('Data', ':6.3f')
    losses = AverageMeter('Loss', ':.4e')
    top1 = AverageMeter('Acc@1', ':6.2f')
    top5 = AverageMeter('Acc@5', ':6.2f')
    progress = ProgressMeter(
        len(train_loader),
        [batch_time, data_time, losses, top1, top5],
        prefix="Epoch: [{}]".format(epoch+1))

    model.train()
    end = time.time()
    for i, (images, target) in enumerate(train_loader):
        data_time.update(time.time() - end)
        images = images.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)

        output = model(images)
        loss = criterion(output, target)

        k = min(5, args.num_classes)
        topk_values = (1,) if k <= 1 else (1, k)
        
        accs = utils.accuracy(output, target, topk=topk_values)
        
        losses.update(loss.item(), images.size(0))
        top1.update(accs[0].item(), images.size(0))
        # Only update top5 if a second accuracy value was actually calculated
        if len(accs) > 1:
            top5.update(accs[1].item(), images.size(0))

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        batch_time.update(time.time() - end)
        end = time.time()

        if i % args.print_freq == 0:
            stats = progress.display(i + 1)
            logger.critical(stats)
    return losses.avg, top1.avg, top5.avg

def validate_per_class(val_loader, model, criterion, args):
    per_instance_preds = Counter()

    def run_validate(loader, base_progress=0):
        all_preds = []
        prediction_mask = []
        with torch.no_grad():
            end = time.time()
            for i, (images, target) in enumerate(loader):
                i = base_progress + i
                if args.gpu is not None and torch.cuda.is_available():
                    images = images.cuda(device_id, non_blocking=True)
                if torch.backends.mps.is_available():
                    images = images.to('mps')
                    target = target.to('mps')
                if torch.cuda.is_available():
                    target = target.cuda(device_id, non_blocking=True)

                output = model(images)
                loss = criterion(output, target)

                # topk_values = (1, 5) if args.num_classes >= 5 else (1,)
                # acc1, acc5 = utils.accuracy(output, target, topk=topk_values)
                k = min(5, args.num_classes)
                topk_values = (1,) if k <= 1 else (1, k)
                
                accs = utils.accuracy(output, target, topk=topk_values)
                
                pred_classes = torch.argmax(output, dim=1).cpu().numpy().tolist()
                labels = target.cpu().numpy().tolist()
                
                per_instance_preds.update(pred_classes)
                losses.update(loss.item(), images.size(0))
                top1.update(accs[0].item(), images.size(0))
                if len(accs) > 1:
                    top5.update(accs[1].item(), images.size(0))

                # pred_classes = torch.argmax(output, dim=1)
                # pred_classes = pred_classes.detach().cpu().numpy().tolist()
                # labels = target.detach().cpu().numpy().tolist()
                # per_instance_preds.update(pred_classes)
                # losses.update(loss.item(), images.size(0))
                # top1.update(acc1.item(), images.size(0))
                # top5.update(acc5.item(), images.size(0))

                pred_mask = np.equal(pred_classes, labels)
                if len(prediction_mask) > 0:
                    prediction_mask = np.concatenate((prediction_mask, pred_mask), axis=0)
                else:
                    prediction_mask = pred_mask

                all_preds.extend(pred_classes)
                batch_time.update(time.time() - end)
                end = time.time()

                if i % args.print_freq == 0:
                    stats = progress.display(i + 1)
                    logger.info(stats)
        return all_preds, prediction_mask

    batch_time = AverageMeter('Time', ':6.3f', Summary.NONE)
    losses = AverageMeter('Loss', ':.4e', Summary.NONE)
    top1 = AverageMeter('Acc@1', ':6.2f', Summary.AVERAGE)
    top5 = AverageMeter('Acc@5', ':6.2f', Summary.AVERAGE)
    progress = ProgressMeter(len(val_loader), [batch_time, losses, top1, top5], prefix='Per-Class Test: ')

    model.eval()
    all_preds, prediction_mask = run_validate(val_loader)
    if args.distributed:
        top1.all_reduce()
        top5.all_reduce()

    summ_stats = progress.display_summary()
    logger.info(summ_stats)
    return top1.avg, per_instance_preds, prediction_mask, all_preds

def validate(val_loader, model, criterion, args):

    def run_validate(loader, base_progress=0):
        with torch.no_grad():
            end = time.time()
            for i, (images, target) in enumerate(loader):
                i = base_progress + i
                if args.gpu is not None and torch.cuda.is_available():
                    images = images.cuda(device_id, non_blocking=True)
                if torch.backends.mps.is_available():
                    images = images.to('mps')
                    target = target.to('mps')
                if torch.cuda.is_available():
                    target = target.cuda(device_id, non_blocking=True)

                output = model(images)
                loss = criterion(output, target)

                k = min(5, args.num_classes)
                topk_values = (1,) if k <= 1 else (1, k)
                
                accs = utils.accuracy(output, target, topk=topk_values)
                
                losses.update(loss.item(), images.size(0))
                top1.update(accs[0].item(), images.size(0))
                # Only update top5 if a second accuracy value was actually calculated
                if len(accs) > 1:
                    top5.update(accs[1].item(), images.size(0))


                batch_time.update(time.time() - end)
                end = time.time()

                if i % args.print_freq == 0:
                    stats = progress.display(i + 1)
                    logger.critical(stats)

    batch_time = AverageMeter('Time', ':6.3f', Summary.NONE)
    losses = AverageMeter('Loss', ':.4e', Summary.NONE)
    top1 = AverageMeter('Acc@1', ':6.2f', Summary.AVERAGE)
    top5 = AverageMeter('Acc@5', ':6.2f', Summary.AVERAGE)
    progress = ProgressMeter(len(val_loader), [batch_time, losses, top1, top5], prefix='Test: ')

    model.eval()
    run_validate(val_loader)
    if args.distributed:
        top1.all_reduce()
        top5.all_reduce()

    summ_stats = progress.display_summary()
    logger.critical(summ_stats)
    return top1.avg

def evaluate(val_loader, model, criterion, device, args):
    model.eval()
    losses = AverageMeter('Loss', ':.4e')
    top1 = AverageMeter('Acc@1', ':6.2f')
    top5 = AverageMeter('Acc@5', ':6.2f')

    with torch.no_grad():
        for images, target in val_loader:
            images = images.to(device)
            target = target.to(device)

            output = model(images)
            loss = criterion(output, target)
            # acc1, acc5 = utils.accuracy(output, target, topk=(1, 5))

            # losses.update(loss.item(), images.size(0))
            # top1.update(acc1.item(), images.size(0))
            # top5.update(acc5.item(), images.size(0))
            k = min(5, args.num_classes)
            topk_values = (1,) if k <= 1 else (1, k)
            
            accs = utils.accuracy(output, target, topk=topk_values)

            losses.update(loss.item(), images.size(0))
            top1.update(accs[0].item(), images.size(0))
            if len(accs) > 1:
                top5.update(accs[1].item(), images.size(0))

    return losses.avg, top1.avg, top5.avg

def save_checkpoint(args, state, epoch, is_best, filename='checkpoint.pth.tar'):
     if is_best:
        if args.trainer_type == "MT_Augmented":
            logger.critical(f"Saving new best model at epoch {epoch+1} with All_Acc: {state['best_val_acc_all']:.2f}%, Thrash_Acc: {state['best_val_acc_thrash']:.2f}%")
        else:
            logger.critical(f"Saving new best model at epoch {epoch+1} with Acc@1: {state['best_acc1']:.2f}%")

        best_ckpt_path = os.path.join(ckpt_dir, "model_best.pth.tar")
        torch.save(state, best_ckpt_path)

class Summary(Enum):
    NONE = 0
    AVERAGE = 1
    SUM = 2
    COUNT = 3

class AverageMeter(object):
    def __init__(self, name, fmt=':f', summary_type=Summary.AVERAGE):
        self.name = name
        self.fmt = fmt
        self.summary_type = summary_type
        self.reset()
    def reset(self):
        self.val = 0; self.avg = 0; self.sum = 0; self.count = 0
    def update(self, val, n=1):
        self.val = val; self.sum += val * n; self.count += n; self.avg = self.sum / self.count
    def all_reduce(self):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        total = torch.tensor([self.sum, self.count], dtype=torch.float32, device=device)
        dist.all_reduce(total, dist.ReduceOp.SUM, async_op=False)
        self.sum, self.count = total.tolist()
        self.avg = self.sum / self.count
    def __str__(self):
        fmtstr = '{name} {val' + self.fmt + '} ({avg' + self.fmt + '})'
        return fmtstr.format(**self.__dict__)
    def summary(self):
        fmtstr = ''
        if self.summary_type is Summary.NONE: fmtstr = ''
        elif self.summary_type is Summary.AVERAGE: fmtstr = '{name} {avg:.3f}'
        elif self.summary_type is Summary.SUM: fmtstr = '{name} {sum:.3f}'
        elif self.summary_type is Summary.COUNT: fmtstr = '{name} {count:.3f}'
        else: raise ValueError('invalid summary type %r' % self.summary_type)
        return fmtstr.format(**self.__dict__)

class ProgressMeter(object):
    def __init__(self, num_batches, meters, prefix=""):
        self.batch_fmtstr = self._get_batch_fmtstr(num_batches)
        self.meters = meters
        self.prefix = prefix
    def display(self, batch):
        entries = [self.prefix + self.batch_fmtstr.format(batch)]
        entries += [str(meter) for meter in self.meters]
        return '\t'.join(entries)
    def display_summary(self):
        entries = [" *"]
        entries += [meter.summary() for meter in self.meters]
        return ' '.join(entries)
    def _get_batch_fmtstr(self, num_batches):
        num_digits = len(str(num_batches // 1))
        fmt = '{:' + str(num_digits) + 'd}'
        return '[' + fmt + '/' + fmt.format(num_batches) + ']'

def get_sample_stats_classwise(df_val, model, criterion, args, class_name_map=None):
    class_stats_epoch = {}
    class_predictions_epoch = {}
    class_per_label_predictions_epoch = {}
    class_masks_epoch = {}
    
    unique_classes = df_val['label'].unique()
    for uni_class in unique_classes:
        class_name = class_name_map.get(uni_class, f"Class_{uni_class}") if class_name_map else f"Class_{uni_class}"
        logger.critical(f"--- Per-class evaluation for: {class_name} ---")
        df_class_val = df_val[df_val['label'] == uni_class]
        
        normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        if args.arch == 'resnet50':
            val_dataset = CustomImageDataset(df_class_val, transform=transforms.Compose([
                transforms.ToPILImage(),
                transforms.Resize(256, interpolation=transforms.InterpolationMode.BILINEAR),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                normalize,
            ]))
        elif args.arch == 'vit_b_16':
            val_dataset = CustomImageDataset(df_class_val, transform=transforms.Compose([
                transforms.ToPILImage(),
                transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                normalize,
            ]))
           
        val_loader = torch.utils.data.DataLoader(
            val_dataset, batch_size=args.batch_size, shuffle=False,
            num_workers=args.workers, pin_memory=True
        )

        top_1_acc, label_preds, prediction_mask, predicted_labels = validate_per_class(val_loader, model, criterion, args)
        
        logger.critical(f"--- Finished evaluation for: {class_name} | Accuracy: {top_1_acc:.2f}% ---")
        
        class_per_label_predictions_epoch[uni_class] = predicted_labels
        class_stats_epoch[uni_class] = top_1_acc
        class_predictions_epoch[uni_class] = label_preds
        class_masks_epoch[uni_class] = prediction_mask

    return class_stats_epoch, class_predictions_epoch, class_per_label_predictions_epoch, class_masks_epoch

if __name__ == '__main__':
    main()
    print("Model training script finished.")