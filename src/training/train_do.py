import argparse
import os

# --- Argument Parsing (from your original script) ---
parser = argparse.ArgumentParser(description='DO Training')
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
parser.add_argument('--lr', dest='lr', type=float)
parser.add_argument('--lr_warmup_epochs', type=int)
parser.add_argument('--lr_warmup_decay',  type=float)
parser.add_argument('--lr_min', default=0.0, type=float)
parser.add_argument('--label_smoothing', type=float)
parser.add_argument("--mixup_alpha",  type=float)
parser.add_argument("--cutmix_alpha", type=float)
parser.add_argument("--auto_augment_policy", default='ta_wide', type=str)
parser.add_argument("--random_erasing", type=float)
parser.add_argument("--use_v2", type=bool, default=False)
parser.add_argument("--model_ema", type=str)
parser.add_argument("--model_ema_steps",type=int,default=32)
parser.add_argument("--model_ema_decay",type=float, default=0.99998)
parser.add_argument('--momentum', default=0.9, type=float, metavar='M')
parser.add_argument('--weight_decay',  type=float)
parser.add_argument('--print_freq', default=10, type=int)
parser.add_argument('--resume', type=str)
parser.add_argument('--evaluate', dest='evaluate', default=False)
parser.add_argument('--pretrained',type=str)
parser.add_argument('--world-size', default=-1, type=int)
parser.add_argument('--rank', default=-1, type=int)
parser.add_argument('--dist_url', default='tcp://224.66.41.62:23456', type=str)
parser.add_argument('--dist_backend', default='nccl', type=str)
parser.add_argument('--gpu', type=int)
parser.add_argument('--multiprocessing_distributed', action='store_true')
parser.add_argument('--seed', type=int, help="seed for pandas sampling")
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

import random
import shutil
import time
import warnings
from enum import Enum
import yaml
import pickle
import numpy as np
import pandas as pd
import torch
import torch.backends.cudnn as cudnn
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.parallel
import torch.optim
import torch.utils.data
import torch.utils.data.distributed
import torchvision.models as models
from torchvision.models import ResNet50_Weights, ViT_B_16_Weights
import torchvision.transforms as transforms
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from utils.dataset import CustomImageDataset
import hashlib
import logging
from utils.configs import dataset_root_paths, dataset_configs
from collections import Counter
from utils.transforms import get_mixup_cutmix
from torch.utils.data.dataloader import default_collate
from utils import utils
import matplotlib.pyplot as plt

args = parser.parse_args()
os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
device_id = 0

# --- Handle bash boolean variables ---
def to_bool(s): return s is not None and s.lower() in ['true', '1']

args.pretrained = to_bool(args.pretrained)
args.freeze_layers = to_bool(args.freeze_layers)
args.new_classifier = to_bool(args.new_classifier)
args.test_per_class = to_bool(args.test_per_class)
args.model_ema = to_bool(args.model_ema)
args.finetune = to_bool(args.finetune) # Important for finetune logic

# --- Directory and Logging Setup ---
best_acc1 = 0
root_config = args.root_hash_config
mt_root_directory = os.path.join(args.mycroft_base_dir, f"{root_config}_{hashlib.md5(root_config.encode('UTF-8')).hexdigest()}")
expr_config = args.do_hash_config
expr_name = f"{args.trainer_type}_{hashlib.md5(expr_config.encode('UTF-8')).hexdigest()}"
expr_dir = os.path.join(mt_root_directory, expr_name)
ckpt_dir = os.path.join(expr_dir, "Checkpoints"); metrics_dir = os.path.join(expr_dir, "Metrics")
os.makedirs(ckpt_dir, exist_ok=True); os.makedirs(metrics_dir, exist_ok=True)
logging_path = os.path.join(expr_dir, "train_val_log.log")
logging.basicConfig(filename=logging_path, format='%(asctime)s %(message)s', filemode='w')
logger = logging.getLogger(); logger.setLevel(logging.INFO)
with open(os.path.join(expr_dir, "Config.yaml"), 'w') as f: yaml.dump(vars(args), f)


# --- Utility Classes ---
class Summary(Enum):
    NONE = 0; AVERAGE = 1; SUM = 2; COUNT = 3
class AverageMeter(object):
    def __init__(self, name, fmt=':f', summary_type=Summary.AVERAGE):
        self.name=name; self.fmt=fmt; self.summary_type=summary_type; self.reset()
    def reset(self):
        self.val=0; self.avg=0; self.sum=0; self.count=0
    def update(self, val, n=1):
        self.val=val; self.sum+=val*n; self.count+=n; self.avg=self.sum/self.count
    def __str__(self):
        fmtstr = '{name} {val' + self.fmt + '} ({avg' + self.fmt + '})'
        return fmtstr.format(**self.__dict__)
    def summary(self):
        fmtstr = ''
        if self.summary_type is Summary.NONE: fmtstr = ''
        elif self.summary_type is Summary.AVERAGE: fmtstr = '{name} {avg:.3f}'
        else: raise ValueError(f'invalid summary type {self.summary_type}')
        return fmtstr.format(**self.__dict__)
class ProgressMeter(object):
    def __init__(self, num_batches, meters, prefix=""):
        self.batch_fmtstr=self._get_batch_fmtstr(num_batches); self.meters=meters; self.prefix=prefix
    def display(self, batch):
        entries = [self.prefix + self.batch_fmtstr.format(batch)] + [str(meter) for meter in self.meters]
        return '\t'.join(entries)
    def display_summary(self):
        entries = [" *"] + [meter.summary() for meter in self.meters]
        return ' '.join(entries)
    def _get_batch_fmtstr(self, num_batches):
        num_digits = len(str(num_batches // 1)); fmt = '{:' + str(num_digits) + 'd}'; return f'[{fmt}/{fmt.format(num_batches)}]'

def prepare_dataframe(df, base_path, path_column='img_path'):
    if path_column not in df.columns or df.empty or os.path.isabs(df[path_column].iloc[0]): return df
    df[path_column] = df[path_column].apply(lambda x: os.path.join(base_path, x))
    return df

# --- PLOTTING FUNCTION ---
def plot_do_results(metrics_df, best_epoch, best_acc1, args, metrics_dir):
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(32, 9))
    #best_row = metrics_df.loc[metrics_df['epoch'] == best_epoch].iloc[0] if best_epoch > 0 and not metrics_df.empty else None
    best_row = metrics_df.loc[metrics_df['epoch'] == best_epoch].iloc[0] if best_epoch > 0 and not metrics_df.empty and best_epoch in metrics_df['epoch'].values else None
    def get_label(base_label, key, format_str):
        if best_row is not None and pd.notna(best_row.get(key)):
            if '%' in format_str: return f"{base_label}: {best_row[key]:{format_str.replace('%','')}}%"
            return f"{base_label}: {best_row[key]:{format_str}}"
        return base_label

    ax1.plot(metrics_df['epoch'], metrics_df['train_loss'], label=get_label("Train Loss", "train_loss", ".4f"), color='skyblue')
    ax1.plot(metrics_df['epoch'], metrics_df['val_loss'], label=get_label("Val Loss", "val_loss", ".4f"), color='blue')
    ax2.plot(metrics_df['epoch'], metrics_df['train_acc1'], label=get_label("Train Acc@1", "train_acc1", ".2f%"), color='skyblue')
    ax2.plot(metrics_df['epoch'], metrics_df['val_acc1'], label=get_label("Val Acc@1", "val_acc1", ".2f%"), color='blue', linewidth=2)
    ax3.plot(metrics_df['epoch'], metrics_df['learning_rate'], label=get_label("Learning Rate", "learning_rate", ".1e"), color='gray')
    
    if best_epoch > 0:
        ax2.plot(best_epoch, best_acc1, marker='*', markersize=15, color='gold', zorder=10, label=f'Best Val Acc: {best_acc1:.2f}%')
        for ax in [ax1, ax2, ax3]: ax.axvline(x=best_epoch, color='black', linestyle='--')
    
    ax1.set(title='Loss vs. Epoch', xlabel='Epoch', ylabel='Loss');
    ax2.set(title=f'Accuracy (Best @ Epoch {best_epoch})', xlabel='Epoch', ylabel='Accuracy (%)')
    ax3.set(title='Learning Rate Schedule', xlabel='Epoch', ylabel='LR')
    for ax in [ax1, ax2, ax3]: ax.legend(loc='best', fontsize='small'); ax.grid(True, linestyle=':', alpha=0.6)
    
    fig.suptitle(f"DO Baseline - {args.original_dataset} ({args.arch}) - Seed {args.seed}", fontsize=16)
    fig.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(os.path.join(metrics_dir, "DO_train_val_plot.png"), dpi=150); plt.close()
    logger.critical(f"Saved final plot to {os.path.join(metrics_dir, 'DO_train_val_plot.png')}")

def main():
    # if args.seed is not None: random.seed(args.seed); torch.manual_seed(args.seed); np.random.seed(args.seed); cudnn.deterministic=True
    # main_worker(args.gpu, 1, args)
    if args.seed is not None:
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        cudnn.deterministic = True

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
    global best_acc1; best_epoch = 0; args.gpu = gpu
    logger.critical(f"Use GPU: {args.gpu} for training")
    
    if args.distributed:
        if args.dist_url == "env://" and args.rank == -1:
            args.rank = int(os.environ["RANK"])
        if args.multiprocessing_distributed:
            args.rank = args.rank * ngpus_per_node + gpu
        dist.init_process_group(backend=args.dist_backend, init_method=args.dist_url,
                                world_size=args.world_size, rank=args.rank)

    temp_train_path = os.path.join(dataset_root_paths[args.original_dataset], dataset_configs[args.original_dataset]['train'][args.original_config])
    df_temp_train = pd.read_pickle(temp_train_path)
    class_name_map = dict(zip(df_temp_train['label'], df_temp_train['class']))
    args.num_classes = len(df_temp_train['label'].unique())
    logger.critical(f"Found {args.num_classes} classes.")
    del df_temp_train
    
    logger.critical(f"=> using pre-trained model {args.arch}")
    if args.arch == 'resnet50':
        weights = ResNet50_Weights.IMAGENET1K_V2 if args.pretrained else None
        model = models.resnet50(weights=weights)
        if args.new_classifier:
            model.fc = nn.Linear(model.fc.in_features, args.num_classes)
    elif args.arch == 'vit_b_16':
        weights = ViT_B_16_Weights.IMAGENET1K_V1 if args.pretrained else None
        model = models.vit_b_16(weights=weights)
        if args.new_classifier:
            model.heads.head = nn.Linear(model.heads.head.in_features, args.num_classes)
    else:
        raise ValueError(f"Unknown architecture: {args.arch}. Please choose 'resnet50' or 'vit_b_16'.")
    model = model.to(device_id)
    if args.distributed:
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

    device = torch.device(f'cuda:{device_id}')
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing).to(device)
    optimizer = torch.optim.SGD(model.parameters(), args.lr, momentum=args.momentum, weight_decay=args.weight_decay)
    assert args.epochs > args.lr_warmup_epochs, "Total epochs must be > warmup epochs"
    main_scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs - args.lr_warmup_epochs, eta_min=args.lr_min)
    warmup_scheduler = LinearLR(optimizer, start_factor=args.lr_warmup_decay, total_iters=args.lr_warmup_epochs)
    scheduler = SequentialLR(optimizer, schedulers=[warmup_scheduler, main_scheduler], milestones=[args.lr_warmup_epochs])
    if args.resume and os.path.isfile(args.resume):
        logger.info(f"=> loading checkpoint '{args.resume}'")
        loc = f'cuda:{device_id}'
        checkpoint = torch.load(args.resume, map_location=loc)
        args.start_epoch = checkpoint['epoch']
        best_acc1 = checkpoint['best_acc1']
        model.load_state_dict(checkpoint['state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        scheduler.load_state_dict(checkpoint['scheduler'])
        logger.info(f"=> loaded checkpoint '{args.resume}' (epoch {checkpoint['epoch']})")
    elif args.resume:
        logger.warning(f"=> no checkpoint found at '{args.resume}'")
    logger.critical("--- Loading and preparing datasets ---")
    original_dataset_path = dataset_root_paths[args.original_dataset]
    train_path = os.path.join(original_dataset_path, dataset_configs[args.original_dataset]['train'][args.original_config])
    df_train = prepare_dataframe(pd.read_pickle(train_path), original_dataset_path)
    val_path = os.path.join(original_dataset_path, dataset_configs[args.original_dataset]['val'][args.original_config])
    df_val = prepare_dataframe(pd.read_pickle(val_path), original_dataset_path)
    df_train = df_train.sample(frac=1, random_state=args.seed)
    df_test = df_val
    logger.info(f"Total training samples: {len(df_train)}")
    logger.info(f"Total validation samples: {len(df_val)}")

    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    if args.arch == 'resnet50':
        train_transform = transforms.Compose([transforms.ToPILImage(), transforms.RandomResizedCrop(224), transforms.RandomHorizontalFlip(), transforms.ToTensor(), normalize])
        val_transform = transforms.Compose([transforms.ToPILImage(), transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(), normalize])
    elif args.arch == 'vit_b_16':
        train_transform = transforms.Compose([transforms.ToPILImage(), transforms.Resize((224, 224)), transforms.RandomHorizontalFlip(), transforms.TrivialAugmentWide(), transforms.ToTensor(), normalize])
        val_transform = transforms.Compose([transforms.ToPILImage(), transforms.Resize((224, 224)), transforms.ToTensor(), normalize])
    train_dataset = CustomImageDataset(df_train, train_transform)
    val_dataset = CustomImageDataset(df_val, val_transform)
    test_dataset = CustomImageDataset(df_test, val_transform)

    if args.distributed:
        train_sampler = torch.utils.data.distributed.DistributedSampler(train_dataset)
        val_sampler = torch.utils.data.distributed.DistributedSampler(val_dataset, shuffle=False, drop_last=True)
        test_sampler = torch.utils.data.distributed.DistributedSampler(test_dataset, shuffle=False, drop_last=True)
    else:
        train_sampler = None
        val_sampler = None
        test_sampler = None

    mixup_cutmix = get_mixup_cutmix(mixup_alpha=args.mixup_alpha, cutmix_alpha=args.cutmix_alpha, num_categories=args.num_classes, use_v2=args.use_v2)
    collate_fn = (lambda batch: mixup_cutmix(*default_collate(batch))) if mixup_cutmix else default_collate
    
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=args.batch_size, shuffle=(train_sampler is None), num_workers=args.workers, pin_memory=True, sampler=train_sampler, collate_fn=collate_fn)

    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=True, sampler=val_sampler)

    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=True, sampler=test_sampler)
    
    if args.evaluate:
        validate(val_loader, model, criterion, args) # Use the robust validate function
        return

    metrics_log = {"epoch": [], "train_loss": [], "train_acc1": [], "train_acc5": [], "val_loss": [], "val_acc1": [], "val_acc5": [], "learning_rate": []}
    
    for epoch in range(args.start_epoch, args.epochs):
        if args.distributed:
            train_sampler.set_epoch(epoch)            
        train_loss, train_acc1, train_acc5 = train(train_loader, model, criterion, optimizer, epoch, device, args)
        val_loss, val_acc1, val_acc5 = validate(val_loader, model, criterion, args) # Use the robust validate function
        scheduler.step()
        
        is_best = val_acc1 > best_acc1
        # Use max() to update best_acc1, just like the old code did before the 'if'
        #current_best_acc1 = best_acc1 # Store the previous best for the state dict
        best_acc1 = max(val_acc1, best_acc1) 
        
        if is_best:
            best_epoch = epoch + 1
            logger.critical(f"New best validation accuracy: {best_acc1:.2f}% at epoch {best_epoch}")
        
        # Save a checkpoint for the current epoch, outside the 'if' block.
        # Include optimizer and scheduler like the old code for proper resuming.
        state_to_save = {
            'epoch': epoch + 1,
            'arch': args.arch,
            'state_dict': model.state_dict(),
            'best_acc1': best_acc1,
            'optimizer': optimizer.state_dict(),
            'scheduler': scheduler.state_dict()
        }
        save_checkpoint(args, state_to_save, epoch, is_best)

        metrics_log["epoch"].append(epoch + 1); metrics_log["train_loss"].append(train_loss); metrics_log["train_acc1"].append(train_acc1); metrics_log["train_acc5"].append(train_acc5)
        metrics_log["val_loss"].append(val_loss); metrics_log["val_acc1"].append(val_acc1); metrics_log["val_acc5"].append(val_acc5); metrics_log["learning_rate"].append(optimizer.param_groups[0]['lr'])
    
    metrics_df = pd.DataFrame(metrics_log)
    metrics_df.to_csv(os.path.join(metrics_dir, "train_val_metrics.csv"), index=False)
    if not metrics_df.empty:
        best_epoch_row = metrics_df.loc[metrics_df['val_acc1'].idxmax()]
        best_epoch = int(best_epoch_row['epoch'])
    plot_do_results(metrics_df, best_epoch, best_acc1, args, metrics_dir)
    
    best_ckpt_path = os.path.join(ckpt_dir, "model_best.pth.tar")
    if os.path.isfile(best_ckpt_path):
        logger.critical(f"--- Final Testing using Best Checkpoint: {best_ckpt_path} ---")
        checkpoint = torch.load(best_ckpt_path, map_location=device)
        model.load_state_dict(checkpoint['state_dict'])
        # test_loss, test_acc1, test_acc5 = evaluate(test_loader, model, criterion, device, args)
        test_loss, test_acc1, test_acc5 = validate(test_loader, model, criterion, args) # Use the robust validate function
        with open(os.path.join(metrics_dir, "test_results.txt"), "w") as f:
            f.write(f"Test Top-1 Accuracy: {test_acc1:.2f}%\n")
            f.write(f"Test Top-5 Accuracy: {test_acc5:.2f}%\n")
            f.write(f"Test Loss: {test_loss:.4f}\n")
    
    if args.test_per_class:
        logger.critical("--- Starting final per-class analysis ---")
        get_sample_stats_classwise(df_val, model, criterion, args, class_name_map, val_transform)

def train(train_loader, model, criterion, optimizer, epoch, device, args):
    batch_time = AverageMeter('Time', ':6.3f'); data_time = AverageMeter('Data', ':6.3f')
    losses = AverageMeter('Loss', ':.4e'); top1 = AverageMeter('Acc@1', ':6.2f'); top5 = AverageMeter('Acc@5', ':6.2f')
    progress = ProgressMeter(len(train_loader), [batch_time, data_time, losses, top1, top5], prefix=f"Epoch: [{epoch+1}]")

    model.train()
    end = time.time()
    for i, (images, target) in enumerate(train_loader):
        data_time.update(time.time() - end)
        images, target = images.to(device, non_blocking=True), target.to(device, non_blocking=True)
        output = model(images); loss = criterion(output, target)
    
        k = min(5, args.num_classes)
        topk_values = (1,) if k <= 1 else (1, k)
        
        accs = utils.accuracy(output, target, topk=topk_values)
        
        losses.update(loss.item(), images.size(0))
        top1.update(accs[0].item(), images.size(0))
        # Only update top5 if a second accuracy value was actually calculated
        if len(accs) > 1:
            top5.update(accs[1].item(), images.size(0))
        optimizer.zero_grad(); loss.backward(); optimizer.step()
        batch_time.update(time.time() - end); end = time.time()
        if i % args.print_freq == 0:
            logger.critical(progress.display(i + 1))
    return losses.avg, top1.avg, top5.avg

# def evaluate(val_loader, model, criterion, device, args):
#     batch_time = AverageMeter('Time', ':6.3f', Summary.NONE); losses = AverageMeter('Loss', ':.4e', Summary.NONE)
#     top1 = AverageMeter('Acc@1', ':6.2f', Summary.AVERAGE); top5 = AverageMeter('Acc@5', ':6.2f', Summary.AVERAGE)
#     progress = ProgressMeter(len(val_loader), [batch_time, losses, top1, top5], prefix='Test: ')
def validate(val_loader, model, criterion, args):
    def run_validate(loader, base_progress=0):
        with torch.no_grad():
            end = time.time()
            for i, (images, target) in enumerate(loader):
                i = base_progress + i
                if args.gpu is not None and torch.cuda.is_available():
                    images = images.cuda(device_id, non_blocking=True)
                if torch.cuda.is_available():
                    target = target.cuda(device_id, non_blocking=True)
                output = model(images)
                loss = criterion(output, target)
                k = min(5, args.num_classes)
                topk_values = (1,) if k <= 1 else (1, k)
                accs = utils.accuracy(output, target, topk=topk_values)
                losses.update(loss.item(), images.size(0))
                top1.update(accs[0].item(), images.size(0))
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

    progress = ProgressMeter(
        len(val_loader) + (args.distributed and (len(val_loader.sampler) * args.world_size < len(val_loader.dataset))),
        [batch_time, losses, top1, top5],
        prefix='Test: ')
    
    model.eval()

    run_validate(val_loader)
    if args.distributed:
        top1.all_reduce()
        top5.all_reduce()
    if args.distributed and (len(val_loader.sampler) * args.world_size < len(val_loader.dataset)):
        aux_val_dataset = Subset(val_loader.dataset, range(len(val_loader.sampler) * args.world_size, len(val_loader.dataset)))
        aux_val_loader = torch.utils.data.DataLoader(
            aux_val_dataset, batch_size=args.batch_size, shuffle=False,
            num_workers=args.workers, pin_memory=True)
        run_validate(aux_val_loader, len(val_loader))
    summ_stats = progress.display_summary()
    logger.critical(summ_stats)
    return losses.avg, top1.avg, top5.avg

def save_checkpoint(args, state, epoch, is_best, filename='checkpoint.pth.tar'):
    ckpt_name = f"{epoch+1}_{filename}"
    filename = os.path.join(ckpt_dir, ckpt_name)
    torch.save(state, filename)
    if is_best:
        logger.critical("Saving new best model")
        best_ckpt_path = os.path.join(ckpt_dir, "model_best.pth.tar")
        shutil.copyfile(filename, best_ckpt_path)

def validate_per_class(val_loader, model, criterion, args):
    # This is the full function from your original train_dvw.py, adapted for DO
    batch_time = AverageMeter('Time', ':6.3f', Summary.NONE)
    losses = AverageMeter('Loss', ':.4e', Summary.NONE)
    top1 = AverageMeter('Acc@1', ':6.2f', Summary.AVERAGE)
    top5 = AverageMeter('Acc@5', ':6.2f', Summary.AVERAGE)
    progress = ProgressMeter(len(val_loader), [batch_time, losses, top1, top5], prefix='Per-Class Test: ')

    per_instance_preds = Counter()
    all_preds, prediction_mask_list = [], []

    model.eval()
    with torch.no_grad():
        end = time.time()
        for i, (images, target) in enumerate(val_loader):
            images = images.to(device_id, non_blocking=True)
            target = target.to(device_id, non_blocking=True)

            output = model(images)
            loss = criterion(output, target)
            # acc1, acc5 = utils.accuracy(output, target, topk=(1, 5))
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
            
            prediction_mask_list.extend(np.equal(pred_classes, labels).tolist())
            all_preds.extend(pred_classes)
            batch_time.update(time.time() - end)
            end = time.time()
            if i % args.print_freq == 0:
                logger.info(progress.display(i + 1))
    
    logger.info(progress.display_summary())
    return top1.avg, per_instance_preds, np.array(prediction_mask_list), all_preds

def get_sample_stats_classwise(df_val, model, criterion, args, class_name_map, val_transform):
    class_stats_epoch, class_predictions_epoch = {}, {}
    class_per_label_predictions_epoch, class_masks_epoch = {}, {}
    
    for uni_class in sorted(df_val['label'].unique()):
        class_name = class_name_map.get(uni_class, f"Class_{uni_class}")
        logger.critical(f"--- Per-class evaluation for: {class_name} ---")
        df_class_val = df_val[df_val['label'] == uni_class]
           
        val_loader = torch.utils.data.DataLoader(
            CustomImageDataset(df_class_val, val_transform),
            batch_size=args.batch_size, shuffle=False, num_workers=args.workers)

        top_1_acc, label_preds, prediction_mask, predicted_labels = validate_per_class(val_loader, model, criterion, args)
        
        logger.critical(f"--- Finished evaluation for: {class_name} | Accuracy: {top_1_acc:.2f}% ---")
        
        class_per_label_predictions_epoch[uni_class] = predicted_labels
        class_stats_epoch[uni_class] = top_1_acc
        class_predictions_epoch[uni_class] = label_preds
        class_masks_epoch[uni_class] = prediction_mask

    agg_class_stats = {
        'accuracy': class_stats_epoch,
        'predictions': class_predictions_epoch,
        'prediction_masks': class_masks_epoch,
        'predicted_labels': class_per_label_predictions_epoch
    }
    with open(os.path.join(metrics_dir, "agg_class_stats.pkl"), 'wb') as f:
        pickle.dump(agg_class_stats, f)

if __name__ == '__main__':
    main()
    print("Model training script finished.")