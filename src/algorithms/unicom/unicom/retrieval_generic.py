import argparse
import math
import os
import random
import time
from functools import partial
from typing import Callable, Dict, Tuple
import numpy as np
import pandas as pd


parser = argparse.ArgumentParser(
    description="retrieval is a command-line tool that provides functionality for fine-tuning the Unicom model on retrieval tasks. With this tool, you can easily adjust the unicom model to achieve optimal performance on a variety of image retrieval tasks. Simply specify the task-specific parameters and let the tool handle the rest.")
parser.add_argument("--batch_size", default=128, type=int, help="The batch size to use for training and inference.")
parser.add_argument("--dataset", default="mycroft_datasets", help="The dataset to load for training and evaluation.")
parser.add_argument("--debug", default=0, type=int, help="A flag indicating whether to run the code in debug mode (with additional logging or other debugging aids).")
parser.add_argument("--epochs", type=int, default=32, help="The number of epochs to train the model for.")
parser.add_argument("--eval", default=True, type=bool, help="A flag indicating whether to run model evaluation after training.")
parser.add_argument("--lr", type=float, default=0.0001, help="The learning rate to use for training the model.")
parser.add_argument("--lr_pfc_weight", type=float, default=5.0, help="The weight to apply to the learning rate for the Partial FC layer during training. Sure, when fine-tuning a pre-trained neural network, it is usually recommended to adjust the learning rates of different layers in order to achieve better performance. For example, the learning rate of the backbone layers (i.e., the pre-trained layers) should be set lower because they already have learned features, while the learning rate of the Partial FC layer should be set higher, as it needs to adapt to the new task.")
parser.add_argument("--input_size", default=224, type=int, help="The size of the input images for the model.")
parser.add_argument("--gradient_acc", default=1, type=int, help="The number of times gradients are accumulated before updating the model's parameters.")
parser.add_argument("--model_name", default="ViT-B/32", help="The name of the pre-trained model to use for feature extraction.")
parser.add_argument("--margin_loss_m1", type=float, default=1.0, help="The margin parameter (m1) for the margin loss function.")
parser.add_argument("--margin_loss_m2", type=float, default=0.3, help="The margin parameter (m1) for the margin loss function.")
parser.add_argument("--margin_loss_m3", type=float, default=0.0, help="The margin parameter (m3) for the margin loss function.")
parser.add_argument("--margin_loss_s", type=float, default=32, help="The scale parameter (s) for the margin loss function.")
parser.add_argument("--margin_loss_filter", type=float, default=0.0, help="The filter parameter for the margin loss function.")
parser.add_argument("--num_workers", default=8, type=int, help="The number of workers to use for data loading.")
parser.add_argument("--num_feat", default=None, type=int, help="This parameter is used to set the dimensionality of the features sampled for use in model training and evaluation. ")
parser.add_argument("--optimizer", default="adamw", help="The optimizer to use for the training process, default is AdamW.")
parser.add_argument("--output_dim", type=int, default=768, help="The desired dimensionality of the output embeddings in ViT.")
parser.add_argument("--output", default="/tmp/tmp_for_training", help="")
parser.add_argument("--resume", default="NULL", help="The path to a saved checkpoint to resume training from.")
parser.add_argument("--sample_rate", default=1.0, type=float, help="The negative sample rate to be used for partial FC. It helps to reduce memory usage, increase training speed And can significantly improve performance on datasets with high levels of noise")
parser.add_argument("--seed", type=int, default=1024, help="The random seed to use for reproducibility.")
parser.add_argument("--transform", default=None, type=str, help="Transform in pytorch dataloader.")
parser.add_argument("--weight_decay", type=float, default=0, help="Weight Decay.")
parser.add_argument("--color_jitter", type=float, default=0.4, help="The amount of color jittering to apply during data augmentation.")
parser.add_argument("--aa", type=str, default='rand-m9-mstd0.5-inc1', help="The amount of color jittering to apply during data augmentation. The default value is 'rand-m9-mstd0.5-inc1'. ")
parser.add_argument("--reprob", type=float, default=0.25, help="The probability of replacing pixels during training using CutOut.")
parser.add_argument("--remode", type=str, default="pixel", help="The mode of replacement to use during training when using CutOut.")
parser.add_argument("--recount", type=int, default=1, help="")
# Mycroft arguments (updated from Enola)
parser.add_argument('--home_dir')
parser.add_argument('--mycroft_base_dir')
parser.add_argument('--root_hash_config', type=str)
parser.add_argument('--mt_hash_config', type=str)
parser.add_argument('--do_hash_config', type=str)
parser.add_argument('--unicom_hash_config', type=str)
parser.add_argument("--top_k", type=int, default=200, help="")
parser.add_argument('--DO_dataset', type=str)
parser.add_argument('--DO_config', type=str)
parser.add_argument('--MT_dataset', type=str)
parser.add_argument('--MT_config', type=str)
parser.add_argument('--gpu', type=int)

args = parser.parse_args()
rank = int(os.getenv("RANK", "0"))
local_rank = int(os.getenv("LOCAL_RANK", "0"))
world_size = int(os.getenv("WORLD_SIZE", "1"))
#torch.cuda.set_device(local_rank)

os.environ['CUDA_VISIBLE_DEVICES']=str(args.gpu)


import PIL
import torch
from torch import distributed, optim
from torch.nn.functional import normalize
from torch.utils.data import DataLoader, Dataset
from torch.utils.data import DistributedSampler as _DistributedSampler
from torch.utils.data import Subset
from torchvision import transforms
import sys
import unicom
from partial_fc import CombinedMarginLoss, PartialFC_V2
import hashlib
import yaml

# Updated sys.path to be more generic
basepath = os.path.join(args.home_dir, 'training')
sys.path.append(basepath)
from utils import configs


root_config = args.root_hash_config
root_config_hash = (hashlib.md5(root_config.encode('UTF-8')))
mt_config = root_config + "_" + root_config_hash.hexdigest()
args.root_hash_config = root_config_hash.hexdigest()
# Every file should be created inside this directory
# Updated to use mycroft_base_dir
mt_root_directory = os.path.join(args.mycroft_base_dir, mt_config)

do_config = args.do_hash_config
do_config_hash = (hashlib.md5(do_config.encode('UTF-8')))
do_config_hash = do_config_hash.hexdigest()

args.do_hash_config = do_config_hash

mt_hash_config = args.mt_hash_config
mt_hash_config = (hashlib.md5(mt_hash_config.encode('UTF-8'))).hexdigest()
args.mt_hash_config = mt_hash_config 

# DO's dataset path
do_dataset_path = configs.dataset_root_paths[args.DO_dataset]
#TODO change to 'train'
do_train_config = configs.dataset_configs[args.DO_dataset]['train'][args.DO_config]
do_train_path = os.path.join(do_dataset_path, do_train_config)
args.do_train_path = do_train_path

# Retrievals dir for unicom
unicom_retrievals_folder = "Retrievals/Unicom"
unicom_retrievals_dir = os.path.join(mt_root_directory, unicom_retrievals_folder)
unicom_config = args.unicom_hash_config
unicom_config_hash = hashlib.md5(unicom_config.encode('UTF-8')).hexdigest()
args.unicom_hash_config = unicom_config_hash
expr_name = f"Unicom_{unicom_config_hash}_{do_config_hash}"
expr_path = os.path.join(mt_root_directory, unicom_retrievals_folder)
expr_dir = os.path.join(expr_path, expr_name)
if not os.path.exists(expr_dir):
    os.mkdir(expr_dir)

datasets_folder = "Datasets"
datasets_dir = os.path.join(mt_root_directory, datasets_folder)
val_config = configs.dataset_configs[args.MT_dataset]['val'][args.MT_config]

new_config = f"_val_empirical_{mt_hash_config}.pkl"
dhard_config = val_config.replace(".pkl", new_config)

val_path = os.path.join(datasets_dir, dhard_config)
dhard_path = val_path
args.dhard_path = dhard_path
print("Dhard path is ", dhard_path)

# Create and save YAML file
expr_config_dict = {}
all_args = args._get_kwargs()
expr_config_dict = {tup[0]:tup[1] for tup in all_args}
yaml_file = os.path.join(expr_dir, "Config.yaml")
with open(yaml_file, 'w') as yaml_out:
    yaml.dump(expr_config_dict, yaml_out)

# New function from the updated classwise script
def prepare_dataframe(df, base_path, path_column='img_path'):
    """
    Ensures the image paths in the DataFrame are absolute by prepending a base path.
    """
    if df.empty or path_column not in df.columns:
        return df
    # If paths are already absolute, do nothing
    if os.path.isabs(df[path_column].iloc[0]):
        return df
    
    print(f"INFO: Prepending base path '{base_path}' to relative paths in column '{path_column}'.")
    df[path_column] = df[path_column].apply(lambda x: os.path.join(base_path, x))
    
    # Optional: Sanity check the first path to make sure it exists
    if not os.path.exists(df[path_column].iloc[0]):
        print(f"CRITICAL WARNING: File not found after path join: {df[path_column].iloc[0]}")
    return df

# Updated get_dataset function to accept dataframes
def get_dataset(df_do, df_mt, transform: Callable, transform_train=None) -> Dict:
    if transform_train is None:
        transform_train = transform
    
    if args.dataset == 'mycroft_datasets':
        # Assuming `mycroft_dataset` class can be initialized with a dataframe
        from dataset.mycroft_dataset import mycroft_dataset 
        trainset = mycroft_dataset(df_do, transform_train)
        testset = mycroft_dataset(df_mt, transform)
        trainset.num_classes = trainset.nb_classes()
        return {"train": trainset, "test": testset, "metric": "rank1"}
    else:
        raise

class WarpModule(torch.nn.Module):
    def __init__(self, model) -> None:
        super().__init__()
        self.model = model

    def forward(self,  x):
        return self.model(x)


def main():
    if world_size >= 1:
        distributed.init_process_group(backend="nccl")

    if args.eval:
        model, transform_clip = unicom.load(args.model_name)
        model = model.cuda()
        model = WarpModule(model)
        
        # === START: New data loading and preparation logic ===
        do_dataset_base_path = configs.dataset_root_paths[args.DO_dataset]
        mt_dataset_base_path = configs.dataset_root_paths[args.MT_dataset]

        do_path = args.do_train_path
        dhard_path = args.dhard_path
        
        print(f"Loading DO (gallery) dataframe from: {do_path}")
        df_do = pd.read_pickle(do_path)
        
        print(f"Loading MT/D_hard (query) dataframe from: {dhard_path}")
        df_mt = pd.read_pickle(dhard_path)

        print("Preparing DO dataframe...")
        df_do = prepare_dataframe(df_do, do_dataset_base_path)
        
        print("Preparing MT/D_hard dataframe...")
        df_mt = prepare_dataframe(df_mt, mt_dataset_base_path)
        # === END: New data loading and preparation logic ===

        # Updated call to get_dataset
        dataset_dict: Dict = get_dataset(df_do, df_mt, transform_clip)
        
        # Original evaluation call is preserved
        score = evaluation(model, dataset_dict,
                           args.batch_size, args.num_workers)
        if rank == 0:
            if isinstance(score, Tuple):
                for i in score:
                    print(i, end=",")
            else:
                print(score, end=",")
    else:
        # Fine-tuning logic
        if rank == 0:
            for arg in vars(args):
                print(format(arg, '<20'), format(str(getattr(args, arg)), '<'))
        if args.model_name == "ViT-L/14@336px":
            transform_train = get_transform(336)
            transform_test = get_transform(336, is_train=False)
        else:
            transform_train = get_transform(224)
            transform_test = get_transform(224, is_train=False)

        model, transform_clip = unicom.load(args.model_name)
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
        model = WarpModule(model)
        if args.transform == "origin_clip":
            transform_train = transform_test = transform_clip

        # === START: New data loading and preparation logic for training ===
        do_dataset_base_path = configs.dataset_root_paths[args.DO_dataset]
        mt_dataset_base_path = configs.dataset_root_paths[args.MT_dataset]
        
        do_path = args.do_train_path
        dhard_path = args.dhard_path
        
        df_do = pd.read_pickle(do_path)
        df_mt = pd.read_pickle(dhard_path)

        df_do = prepare_dataframe(df_do, do_dataset_base_path)
        df_mt = prepare_dataframe(df_mt, mt_dataset_base_path)
        # === END: New data loading and preparation logic for training ===

        # Updated call to get_dataset
        dataset_dict: Dict = get_dataset(df_do, df_mt, transform_test, transform_train)
        
        dataset_train = dataset_dict['train']
        model.train()
        model.cuda()
        backbone = torch.nn.parallel.DistributedDataParallel(
            module=model,
            bucket_cap_mb=32,
            find_unused_parameters=True,
            static_graph=True)
        margin_loss = CombinedMarginLoss(
            args.margin_loss_s,
            args.margin_loss_m1,
            args.margin_loss_m2,
            args.margin_loss_m3,
            args.margin_loss_filter
        )
        if args.optimizer == "adamw":
            module_partial_fc = PartialFC_V2(
                margin_loss, args.output_dim, dataset_train.num_classes,
                args.sample_rate, False, sample_num_feat=args.num_feat)
            module_partial_fc.train().cuda()
            opt = torch.optim.AdamW(
                params=[
                    {"params": backbone.parameters()},
                    {"params": module_partial_fc.parameters(), "lr": args.lr * args.lr_pfc_weight}],
                lr=args.lr, weight_decay=args.weight_decay)
        elif args.optimizer == "sgd":
            module_partial_fc = PartialFC_V2(
                margin_loss, args.output_dim, dataset_train.num_classes,
                args.sample_rate, False, sample_num_feat=args.num_feat)
            module_partial_fc.train().cuda()
            opt = torch.optim.SGD(
                params=[
                    {"params": backbone.parameters()},
                    {"params": module_partial_fc.parameters(), "lr": args.lr * args.lr_pfc_weight}],
                lr=args.lr, weight_decay=args.weight_decay)
        else:
            raise ValueError(f"{args.optimizer} is wrong")

        num_train_set = len(dataset_train)
        train_sampler = DistributedSampler(
            dataset_train, num_replicas=world_size,
            rank=rank, shuffle=True)
        init_fn = partial(
            worker_init_fn, num_workers=args.num_workers,
            rank=rank, seed=args.seed)
        loader_train = DataLoader(
            dataset_train,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            worker_init_fn=init_fn,
            sampler=train_sampler,
            pin_memory=True,
            drop_last=True,)

        steps_per_epoch = num_train_set // world_size // args.batch_size + 1
        steps_total = args.epochs * steps_per_epoch

        args.lr_scheduler = "cosine"
        if args.lr_scheduler == "cosine":
            lr_scheduler = optim.lr_scheduler.OneCycleLR(
                optimizer=opt,
                max_lr=[args.lr, args.lr * args.lr_pfc_weight],
                steps_per_epoch=steps_per_epoch,
                epochs=args.epochs,
                pct_start=0.1,
            )
        elif args.lr_scheduler == "linear":
            lr_scheduler = optim.lr_scheduler.LinearLR(
                optimizer=opt, start_factor=1.0, end_factor=0.0,
                total_iters=args.epochs * steps_per_epoch)
        else:
            raise

        callback_func = SpeedCallBack(10, steps_total, args.batch_size)
        auto_scaler = torch.cuda.amp.grad_scaler.GradScaler(
            growth_interval=200)
        global_step = 0
        max_score = 0
        for epoch in range(0, args.epochs):
            if train_sampler is not None:
                train_sampler.set_epoch(epoch)
            for _, (img, local_labels) in enumerate(loader_train):
                img = img.cuda()
                local_labels = local_labels.long().cuda()
                with torch.cuda.amp.autocast(False):
                    local_embeddings = backbone(img)
                local_embeddings.float()

                local_labels = local_labels.cuda()
                loss = module_partial_fc(local_embeddings, local_labels)
                auto_scaler.scale(loss).backward()

                if global_step % args.gradient_acc == 0:
                    auto_scaler.step(opt)
                    auto_scaler.update()
                    opt.zero_grad()

                lr_scheduler.step()
                global_step += 1

                with torch.no_grad():
                    callback_func(
                        lr_scheduler,
                        float(loss),
                        global_step,
                        auto_scaler.get_scale())
            score = evaluation(model, dataset_dict,
                               args.batch_size, num_workers=args.num_workers)
            if isinstance(score, float):
                if score > max_score:
                    max_score = score
            if rank == 0:
                print(f"eval result is {max_score}, epoch is {epoch}")
            model.train()

# The rest of the script is kept the same as your old retrieval_generic.py
# as the changes were related to the data loading pipeline, not the core logic.

class SpeedCallBack(object):
    def __init__(self, frequent, steps_total, batch_size):
        self.batch_size = batch_size
        self.frequent = frequent
        self.steps_total = steps_total
        self.loss_metric = AverageMeter()
        self.rank = int(os.getenv("RANK", "0"))
        self.local_rank = int(os.getenv("LOCAL_RANK", "0"))
        self.world_size = int(os.getenv("WORLD_SIZE", "1"))
        self.time_start = time.time()
        self.init = False
        self.tic = 0

    def __call__(
            self,
            lr_scheduler: optim.lr_scheduler._LRScheduler,
            loss,
            global_step,
            scale):
        assert isinstance(loss, float)

        self.loss_metric.update(loss)
        if global_step > 0 and global_step % self.frequent == 0:
            if self.init:
                try:
                    speed: float = (
                        self.frequent * self.batch_size /
                        (time.time() - self.tic)
                    )
                    self.tic = time.time()
                    speed_total = speed * self.world_size
                except ZeroDivisionError:
                    speed = float("inf")
                    speed_total = float("inf")

                loss_str_format = f"{self.loss_metric.avg :.3f}"
                self.loss_metric.reset()

                time_now = (time.time() - self.time_start) / 3600
                time_total = time_now / ((global_step + 1) / self.steps_total)
                time_for_end = time_total - time_now
                lr_1 = lr_scheduler.get_last_lr()[0]
                lr_2 = lr_scheduler.get_last_lr()[1]
                msg = f"rank:{int(speed) :d} "
                msg += f"total:{int(speed_total) :d} "
                msg += f"lr:[{lr_1 :.8f}][{lr_2 :.8f}] "
                msg += f"step:{global_step :d} "
                msg += f"amp:{int(scale) :d} "
                msg += f"required:{time_for_end :.1f} hours "
                msg += loss_str_format

                if self.rank == 0:
                    print(msg)
            else:
                self.init = True
                self.tic = time.time()


@torch.no_grad()
def euclidean_distance(x, y, topk=2):
    m, n = x.size(0), y.size(0)
    xx = torch.pow(x, 2).sum(1, keepdim=True).expand(m, n)
    yy = torch.pow(y, 2).sum(1, keepdim=True).expand(n, m).t()
    dist = xx + yy
    dist.addmm_(mat1=x, mat2=y.t(), beta=1, alpha=-2)
    dist = dist.clamp(min=1e-12).sqrt()
    return torch.topk(dist, topk, largest=False)

@torch.no_grad()
def get_metric(
        query: torch.Tensor,
        query_label: list,
        key: torch.Tensor,
        key_label: torch.Tensor,
        gallery: torch.Tensor = None,
        gallery_label: list = None,
        l2norm=True,
        metric="rank1"):
    
    if gallery is None:
        key = key.cuda()
        query = query.cuda()
        if l2norm:
            key = normalize(key)
            query = normalize(query)
        if args.num_feat is not None:
            query = query[:, :args.num_feat]
            key = key[:, :args.num_feat]
        query_label = query_label
        key_label = key_label
        list_pred = []
        num_samples = query.size(0) 
        idx = 0
        is_end = 0
        while not is_end:
            if idx + 128 < num_samples:
                end = idx + 128
            else:
                end = num_samples
                is_end = 1
            top_k = args.top_k
            _, index_pt = euclidean_distance(query[idx:end], key, topk=top_k)
            index_np = index_pt.cpu().numpy()[:, 0:top_k]
            list_pred.append(index_np)
            idx += 128
        
        list_pred = np.concatenate(list_pred, axis=0).T
        key_label = np.array(key_label).reshape(-1)
        query_label = np.array(query_label).reshape(1, num_samples)
        query_label = np.repeat(query_label, top_k, axis=0)
        index_check = lambda x : key_label[x]
        vect_func = np.vectorize(index_check)
        pred_index = list_pred
        pred_label = vect_func(pred_index)
        tot_samples = query_label.shape[0] * query_label.shape[1]
        rank_1 = np.sum(query_label == pred_label) / tot_samples
        rank_1 = float(rank_1)
        
        # Save predictions for retriever
        retrieved_config = f"{args.DO_dataset}_{args.DO_config}"
        retrieved_config_path = os.path.join(expr_dir, retrieved_config)
        torch.save(query_label, retrieved_config_path + "_query_label.t")
        torch.save(pred_index, retrieved_config_path + "_pred_index.t")
        torch.save( pred_label, retrieved_config_path + "_pred_label.t")
        return rank_1 * 100
    
    else:
        query = query.cuda()
        query_label = query_label
        gallery = gallery.cuda()
        gallery_label = np.array(gallery_label)
        list_pred = []
        if l2norm:
            query = normalize(query)
            gallery = normalize(gallery)
        if args.num_feat is not None:
            query = query[:, :args.num_feat]
            gallery = gallery[:, :args.num_feat]
        num_feat = query.size(0)
        idx = 0
        is_end = 0
        while not is_end:
            if idx + 128 < num_feat:
                end = idx + 128
            else:
                end = num_feat
                is_end = 1

            _, index_pt = euclidean_distance(query[idx:end], gallery)
            index_np = index_pt.cpu().numpy()[:, 0]
            list_pred.append(index_np)
            idx += 128
        query_label = np.array(query_label).reshape(num_feat)
        pred = np.concatenate(list_pred).reshape(num_feat)
        rank_1 = np.sum(query_label == gallery_label[pred]) / num_feat
        rank_1 = float(rank_1)
        return rank_1 * 100

def get_transform(
        image_size: int = 224,
        is_train: bool = True
):
    from timm.data import create_transform
    mean = (0.48145466, 0.4578275, 0.40821073)
    std = (0.26862954, 0.26130258, 0.27577711)

    if is_train:
        transform = create_transform(
            input_size=image_size,
            is_training=True,
            color_jitter=args.color_jitter,
            auto_augment=args.aa,
            interpolation='bicubic',
            re_prob=args.reprob,
            re_mode=args.remode,
            re_count=args.recount,
            mean=mean,
            std=std,
        )
        return transform

    t = []
    if image_size <= 224:
        crop_pct = 224 / 256
    else:
        crop_pct = 1.0
    size = int(image_size / crop_pct)
    t.append(transforms.Resize(size, interpolation=PIL.Image.BICUBIC))
    t.append(transforms.CenterCrop(image_size))
    t.append(transforms.ToTensor())
    t.append(transforms.Normalize(mean, std))
    return transforms.Compose(t)


def worker_init_fn(worker_id, num_workers, rank, seed):
    worker_seed = num_workers * rank + worker_id + seed
    np.random.seed(worker_seed)
    random.seed(worker_seed)
    torch.manual_seed(worker_seed)


def setup_seed(seed, cuda_deterministic=True):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if cuda_deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True


def sync_random_seed(seed=None, device="cuda"):
    if seed is None:
        seed = np.random.randint(2**31)
    assert isinstance(seed, int)

    rank = int(os.getenv("RANK", "0"))
    world_size = int(os.getenv("WORLD_SIZE", "1"))
    if world_size == 1:
        return seed

    if rank == 0:
        random_num = torch.tensor(seed, dtype=torch.int32, device=device)
    else:
        random_num = torch.tensor(0, dtype=torch.int32, device=device)

    distributed.broadcast(random_num, src=0)
    return random_num.item()


class DistributedSampler(_DistributedSampler):
    def __init__(
        self,
        dataset,
        num_replicas=None,
        rank=None,
        shuffle=True,
        seed=0,
    ):
        super().__init__(dataset, num_replicas=num_replicas, rank=rank, shuffle=shuffle)
        self.seed = sync_random_seed(seed)

    def __iter__(self):
        if self.shuffle:
            g = torch.Generator()
            g.manual_seed(self.epoch + self.seed)
            indices = torch.randperm(len(self.dataset), generator=g).tolist()
        else:
            indices = torch.arange(len(self.dataset)).tolist()
        indices = (indices * math.ceil(self.total_size / len(indices)))[
            : self.total_size
        ]
        assert len(indices) == self.total_size
        indices = indices[self.rank: self.total_size: self.num_replicas]
        assert len(indices) == self.num_samples
        return iter(indices)


def extract_feat(
        model: torch.nn.Module,
        train_dataset: Dataset,
        test_dataset: Dataset,
        batch_size: int,
        num_workers: int) -> Tuple[torch.Tensor, torch.Tensor]:
    model.cuda()
    model.eval()

    n_train_data = len(train_dataset)
    idx_all_rank_train = list(range(n_train_data))
    num_local_train = n_train_data // world_size + int(rank < n_train_data % world_size)
    start = n_train_data // world_size * rank + min(rank, n_train_data % world_size)
    idx_this_rank_train = idx_all_rank_train[start:start + num_local_train]
    
    n_test_data = len(test_dataset)
    idx_all_rank_test = list(range(n_test_data))
    num_local_test = n_test_data // world_size + int(rank < n_test_data % world_size)
    start = n_test_data // world_size * rank + min(rank, n_test_data % world_size)
    idx_this_rank_test = idx_all_rank_test[start:start + num_local_test]
    
    dataset_this_rank_train = Subset(train_dataset, idx_this_rank_train)
    dataset_this_rank_test = Subset(test_dataset, idx_this_rank_test)

    kwargs = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "drop_last": False,
        "shuffle": False
    }
    
    train_dataloader = DataLoader(dataset_this_rank_train, **kwargs)
    test_dataloader = DataLoader(dataset_this_rank_test, **kwargs)
    
    x_train = None
    y_np_train = []
    idx = 0
    for image, label in train_dataloader:
        image = image.cuda()
        embedding = model(image)
        embedding_size: int = embedding.size(1)
        if x_train is None:
            size = [len(dataset_this_rank_train), embedding_size]
            x_train = torch.zeros(*size, device=image.device)
        x_train[idx:idx + embedding.size(0)] = embedding
        y_np_train.append(np.array(label))
        idx += embedding.size(0)
    x_train = x_train.cpu()
    y_np_train = np.concatenate(y_np_train, axis=0)

    if distributed.is_initialized():
        gather_list_x = [None for i in range(world_size)]
        gather_list_y = [None for i in range(world_size)]
        distributed.all_gather_object(gather_list_x, x_train)
        distributed.all_gather_object(gather_list_y, y_np_train)
        x_train = torch.cat(gather_list_x, dim=0)
        y_np_train = np.concatenate(gather_list_y, axis=0)

    x_test = None
    y_np_test = []
    idx = 0
    for image, label in test_dataloader:
        image = image.cuda()
        embedding = model(image)
        embedding_size: int = embedding.size(1)
        if x_test is None:
            size = [len(dataset_this_rank_test), embedding_size]
            x_test = torch.zeros(*size, device=image.device)
        x_test[idx:idx + embedding.size(0)] = embedding
        y_np_test.append(np.array(label))
        idx += embedding.size(0)
    x_test = x_test.cpu()
    y_np_test = np.concatenate(y_np_test, axis=0)

    if distributed.is_initialized():
        gather_list_x = [None for i in range(world_size)]
        gather_list_y = [None for i in range(world_size)]
        distributed.all_gather_object(gather_list_x, x_test)
        distributed.all_gather_object(gather_list_y, y_np_test)
        x_test = torch.cat(gather_list_x, dim=0)
        y_np_test = np.concatenate(gather_list_y, axis=0)

    return (x_train, y_np_train), (x_test, y_np_test)

@torch.no_grad()
def evaluation(model: torch.nn.Module,
               dataset_dict: Dict, batch_size: int, num_workers: int):
    if "test" in dataset_dict:
        train_dataset = dataset_dict["train"]
        test_dataset = dataset_dict["test"]
        (x_train, y_train), (x_test, y_test) = extract_feat(model, train_dataset, test_dataset, batch_size, num_workers)
        metric = get_metric(x_test, y_test, x_train, y_train)
        return metric
    # The other cases were commented out in the original script and are kept that way.

class AverageMeter(object):
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

# This function seems unused in the primary evaluation path but is kept for completeness.
def mean_average_precision(predictions, retrieval_solution, max_predictions=100):
    num_test_images = len(retrieval_solution.keys())
    mean_ap = 0.0
    for key, prediction in predictions.items():
        if key not in retrieval_solution:
            raise ValueError(
                'Test image %s is not part of retrieval_solution' % key)

        ap = 0.0
        already_predicted = set()
        num_expected_retrieved = min(
            len(retrieval_solution[key]), max_predictions)
        num_correct = 0
        for i in range(min(len(prediction), max_predictions)):
            if prediction[i] not in already_predicted:
                if prediction[i] in retrieval_solution[key]:
                    num_correct += 1
                    ap += num_correct / (i + 1)
                already_predicted.add(prediction[i])

        if num_expected_retrieved > 0:
            ap /= num_expected_retrieved
        mean_ap += ap

    mean_ap /= num_test_images
    return mean_ap

# os.environ['CUDA_VISIBLE_DEVICES']="0,1,2,3,4,5,6,7"

if __name__ == "__main__":
    main()