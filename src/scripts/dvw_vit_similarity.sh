# Five main components of the Mycroft Simulator
CREATE_ROOT=true
CONSTRUCT_TEST_VAL_SPLIT=true
TRAIN_MT_BASELINE=true
CONSTRUCT_DHARD=true
TRAIN_DO=true
RUN_MYCROFT=true
CONSTRUCT_D_USEFUL=true
TRAIN_MT_AUGMENTED=true
GENERATE_REPORT=true

#echo $y
BashName=${0##*/}
#x=FileName
# main directory here
BashPath="$PWD"/$BashName
home_dir=<YOUR-PATH>/Mycroft/src
# Generic params  

gpu=1
seed=60 

# Setup the directory for an experiment
#####################################################################   ########################

# MT Root parameters
mycroft_base_dir='<YOUR-PATH>/vit'

mt_dataset="DogsVsWolves"
mt_config="MT_3"
mt_classes=10
THRASH_CLASSES="dogs,wolves" # for spawrious THRASH_CLASSES="" # EMPTY means all classes

MT_dataset_dir='<YOUR-PATH>/datasets/'
do_dataset="DogsVsWolves"
do_config="DO_1"
DO_dataset_dir='<YOUR-PATH>/datasets/'

reports_dir="$mycroft_base_dir/Final_Reports"
mkdir -p "$reports_dir"
echo "Final reports directory created at $reports_dir"

# root_config --> subset
# Hash configs
root_hash_config="MT_${mt_dataset}_${mt_config}_${mt_classes}"

if [ "$CREATE_ROOT" = true ]
then
    cd ${home_dir}/training/utils
    pwd
    # Path to config file 
    config_file="${home_dir}/training/utils/configs.py"
    # Check if the config file path is empty
    if [ -z "$config_file" ]; then
        echo "Error: No config file path provided for changing the path."
        exit 1
    fi
    echo "Updating dataset paths in $config_file..."
    # Call the Python script to update paths
    cd ${home_dir}/training/utils
    python3 update_configs.py "$config_file" "$MT_dataset_dir" "$mt_dataset" "$DO_dataset_dir" "$do_dataset"

    python3 create_directories.py \
    --mycroft_base_dir=$mycroft_base_dir \
    --root_hash_config=$root_hash_config \
    
fi

#############################################################################################



#############################################################################################
# Copy bash script to root dir
cd ${home_dir}/training/utils
    python3 copy_bash.py \
    --mycroft_base_dir=$mycroft_base_dir \
    --root_hash_config=$root_hash_config \
    --bash_script_config=$BashPath


#############################################################################################

# Construct Test/Val splits
#############################################################################################

# Test/val parameters
split_ratio=1
if [ "$CONSTRUCT_TEST_VAL_SPLIT" = true ]
then 
    cd ${home_dir}/training/utils
    echo "Checking if dataset $mt_dataset exists in $MT_dataset_dir ..."
    bash download_datasets.sh "$MT_dataset_dir" "$mt_dataset"
    python3 create_test_val_split.py \
    --mycroft_base_dir=$mycroft_base_dir \
    --root_hash_config=$root_hash_config \
    --seed=$seed \
    --original_dataset=$mt_dataset \
    --original_config=$mt_config \
    --split_ratio=$split_ratio 
fi

#############################################################################################



# Train MT's baseline model
#############################################################################################

# MT train parameters
batch_size=128  
lr=3e-4   
weight_decay=0.05   
lr_warmup_epochs=3 #not used after CosineAnnealingWarmRestarts
lr_warmup_decay=0.01  #not used after CosineAnnealingWarmRestarts 
scheduler="ReduceLROnPlateau"  # choose 'CosineAnnealingWarmRestarts' or 'WarmupCosine'
optimizer="AdamW"  #choose 'AdamW' or 'SGD'
lr_min=1e-6
lr_restart_epochs=15  # This sets T_0. The LR will restart every 10 epochs.
lr_restart_multiplier=1 # T_mult=1 means the restart cycle length stays constant.
# Parameters for ReduceLROnPlateau
lr_plateau_patience=5
lr_plateau_factor=0.2
lr_plateau_verbose=True
label_smoothing=0.1   
mixup_alpha=0  
cutmix_alpha=0   
random_erasing=0   
model_ema=True
epochs=40   
num_eval_epochs=1
resume=False
finetune=False
pretrained=True
freeze_layers=False
seed=$seed
num_classes=10   
new_classifier=True
external_augmentation=False
test_per_class=True
original_dataset=$mt_dataset
original_config=$mt_config
model='vit_b_16'
trainer_type="MT_Baseline"

if [ "$scheduler" = "WarmupCosine" ]; then
    # Hash configuration for Warmup + Cosine Annealing scheduler
    mt_hash_config="${trainer_type}_${original_dataset}_${original_config}_${model}_scheduler-${scheduler}_pretrained-${pretrained}_freeze-layers-${freeze_layers}_lr-${lr}_lr-warmup-epochs-${lr_warmup_epochs}_lr-warmup-decay-${lr_warmup_decay}_batch_size-${batch_size}_lr_min-${lr_min}_label-smoothing-${label_smoothing}_mixup-alpha-${mixup_alpha}_cutmix_alpha-${cutmix_alpha}_random-erasing-${random_erasing}_model-ema-${model_ema}_weight_decay-${weight_decay}_epochs-${epochs}_seed-${seed}"
    # Command-line arguments for this scheduler
    SCHEDULER_ARGS="--scheduler=$scheduler --lr_warmup_epochs=$lr_warmup_epochs --lr_warmup_decay=$lr_warmup_decay"

elif [ "$scheduler" = "CosineAnnealingWarmRestarts" ]; then
    # Hash configuration for Cosine Annealing with Warm Restarts scheduler
    mt_hash_config="${trainer_type}_${original_dataset}_${original_config}_${model}_scheduler-${scheduler}_pretrained-${pretrained}_freeze-layers-${freeze_layers}_lr-${lr}_lr_restart_epochs-${lr_restart_epochs}_lr_restart_multiplier-${lr_restart_multiplier}_batch_size-${batch_size}_lr_min-${lr_min}_label-smoothing-${label_smoothing}_mixup-alpha-${mixup_alpha}_cutmix_alpha-${cutmix_alpha}_random-erasing-${random_erasing}_model-ema-${model_ema}_weight_decay-${weight_decay}_epochs-${epochs}_seed-${seed}"
    # Command-line arguments for this scheduler
    SCHEDULER_ARGS="--scheduler=$scheduler --lr_restart_epochs=$lr_restart_epochs --lr_restart_multiplier=$lr_restart_multiplier"

elif [ "$scheduler" = "ReduceLROnPlateau" ]; then
    # Hash configuration for ReduceLROnPlateau scheduler
    mt_hash_config="${trainer_type}_${original_dataset}_${original_config}_${model}_scheduler-${scheduler}_pretrained-${pretrained}_freeze-layers-${freeze_layers}_lr-${lr}_patience-${lr_plateau_patience}_factor-${lr_plateau_factor}_batch_size-${batch_size}_label-smoothing-${label_smoothing}_mixup-alpha-${mixup_alpha}_cutmix_alpha-${cutmix_alpha}_random-erasing-${random_erasing}_model-ema-${model_ema}_weight_decay-${weight_decay}_epochs-${epochs}_seed-${seed}"
    # Command-line arguments for this scheduler
    SCHEDULER_ARGS="--scheduler=$scheduler --lr_plateau_patience=$lr_plateau_patience --lr_plateau_factor=$lr_plateau_factor --lr_plateau_verbose=$lr_plateau_verbose"
fi

mt_hash_ft_resume_config="${mt_hash_config}"
config_save_path="${reports_dir}/seed_${seed}_mt_baseline_hash_config.txt"
echo "${mt_hash_config}" > "$config_save_path"
echo "Saved MT Baseline config string to $config_save_path"
if [ "$TRAIN_MT_BASELINE" = true ]
then
    cd ${home_dir}/training
    python3 train_mt.py \
    --gpu=$gpu \
    --mycroft_base_dir=$mycroft_base_dir \
    --root_hash_config=$root_hash_config \
    --mt_hash_config=$mt_hash_config \
    --epochs=$epochs \
    --num_eval_epochs=$num_eval_epochs \
    --arch=$model \
    --batch_size=$batch_size \
    --lr=$lr \
    ${SCHEDULER_ARGS} \
    --optimizer=$optimizer \
    --weight_decay=$weight_decay \
    --lr_min=$lr_min \
    --label_smoothing=$label_smoothing \
    --mixup_alpha=$mixup_alpha \
    --cutmix_alpha=$cutmix_alpha \
    --random_erasing=$random_erasing \
    --model_ema=$model_ema \
    --resume=$resume \
    --pretrained=$pretrained \
    --freeze_layers=$freeze_layers \
    --seed=$seed \
    --num_classes=$num_classes \
    --new_classifier=$new_classifier \
    --external_augmentation=$external_augmentation \
    --test_per_class=$test_per_class \
    --original_dataset=$original_dataset \
    --original_config=$original_config \
    --trainer_type=$trainer_type \
    --thrash_classes="$THRASH_CLASSES" 
fi

#############################################################################################


# Create empirical DHard
#############################################################################################

# DHard parameters
bottom_k=2    
per_class_budget=32   
if [ "$CONSTRUCT_DHARD" = true ]
then 
    cd ${home_dir}/training/utils
    python3 create_dhard.py \
    --mycroft_base_dir=$mycroft_base_dir \
    --root_hash_config=$root_hash_config \
    --original_dataset=$mt_dataset \
    --original_config=$mt_config \
    --mt_hash_config=$mt_hash_config \
    --bottom_k=$bottom_k \
    --per_class_budget=$per_class_budget \
    --trainer_type=$trainer_type 
fi


#############################################################################################


# Train DO's baseline model
#############################################################################################

do_seed=60


# DO train parameters
batch_size=256
lr=0.03
weight_decay=1e-04
lr_warmup_epochs=2
lr_warmup_decay=0.01
label_smoothing=0.1
mixup_alpha=0.2
cutmix_alpha=0.2
random_erasing=0.1
model_ema=False
epochs=20   
num_eval_epochs=1
resume=False
finetune=False
pretrained=True
freeze_layers=False
num_classes=10 
new_classifier=True
external_augmentation=False
test_per_class=True
original_dataset=$do_dataset
original_config="$do_config"
model="vit_b_16"
trainer_type="DO"
do_hash_config="${trainer_type}_${original_dataset}_${original_config}_${model}_pretrained-${pretrained}_freeze-layers-${freeze_layers}_lr-${lr}_batch_size-${batch_size}_lr-warmup-epochs-${lr_warmup_epochs}_lr-warmup-decay-${lr_warmup_decay}_label-smoothing-${label_smoothing}_mixup-alpha-${mixup_alpha}_cutmix_alpha-${cutmix_alpha}_random-erasing-${random_erasing}_model-ema-${model_ema}_weight_decay-${weight_decay}_epochs-${epochs}_seed-${do_seed}"

config_save_path="${reports_dir}/seed_${seed}_do_baseline_hash_config.txt"
echo "${do_hash_config}" > "$config_save_path"
echo "Saved DO Baseline config string to $config_save_path"

if [ "$TRAIN_DO" = true ]
then
    cd ${home_dir}/training
     python3 train_do.py \
    --gpu=$gpu \
    --mycroft_base_dir=$mycroft_base_dir \
    --root_hash_config=$root_hash_config \
    --do_hash_config=$do_hash_config \
    --epochs=$epochs \
    --num_eval_epochs=$num_eval_epochs \
    --arch=$model \
    --batch_size=$batch_size \
    --lr=$lr \
    --weight_decay=$weight_decay \
    --lr_warmup_epochs=2 \
    --lr_warmup_decay=0.01 \
    --label_smoothing=0.1 \
    --mixup_alpha=0.2 \
    --cutmix_alpha=0.2 \
    --random_erasing=0.1 \
    --model_ema=$model_ema \
    --resume=$resume \
    --pretrained=$pretrained \
    --freeze_layers=$freeze_layers \
    --seed=$do_seed \
    --num_classes=$num_classes \
    --new_classifier=$new_classifier \
    --external_augmentation=$external_augmentation \
    --test_per_class=$test_per_class \
    --original_dataset=$original_dataset \
    --original_config=$original_config \
    --trainer_type=$trainer_type 
fi

#############################################################################################





# MYCROFT 
#############################################################################################

# MYCROFT Generic
RUN_UNICOM=false
RUN_GRADMATCH=false
RUN_RPC=false
RUN_RANDOM=false
RUN_FULL=false
RUN_SIMILARITY=true

# Per class budget
d_hard_budget=100
num_candidates=32  

# Unicom parameters
top_k=200   

# GradMatch parameters
start=0
end=4
jump_ckpts=1
trn_batch_size=1
val_batch_size=1
tst_batch_size=1000
model_eval_batch_size=512
data_budget=200
select_subset_every=1
per_class='True'
numclasses=10  
model='vit_b_16'
lam2=2  

#RPC Parameters
rpc_checkpoint_idx=2
kernel=laplacel2 #choose from [nngp, laplacel2, ntk, unicom]
RPC_DO_CONFIG="RPC_Special_X"
budget=64
block_size=128
outdir=./results_laplacel2
RPC_DATASET_X_PATH="$DO_dataset_dir/dogs_vs_wolves_only.pkl"
selection_method="local-greedy"  #choose from ["global-greedy", "global-random", "local-greedy", "local-random"]
model='vit_b_16' #choose from ["resnet50","vit_b_16"]
# seed=60
numclasses=10

# Mycroft hash configs
unicom_hash_config="Unicom_DO-dataset-${original_dataset}_DO-config-${original_config}_MT-dataset-${mt_dataset}-MT-config-${mt_config}-top-k-${top_k}_seed-${seed}"
gradmatch_hash_config="GradMatch_DO-dataset-${original_dataset}_DO-config-${original_config}_MT-dataset-${mt_dataset}-MT-config-${mt_config}_model-${arch}_joint_optimization-False_numclasses-${numclasses}_select-subset-every-${select_subset_every}_num-candidates-${num_candidates}_train-batch-size-${trn_batch_size}_model-eval-batch-size-${model_eval_batch_size}_start-${start}_end-${end}_jump-ckpts-${jump_ckpts}_per-class-${per_class}_seed-${seed}"
rpc_hash_config="RPC_DO-dataset-${original_dataset}_DO-config-${original_config}_MT-dataset-${mt_dataset}-MT-config-${mt_config}_kernel-${kernel}_budget-${budget}_ckpt-idx-${rpc_checkpoint_idx}_seed-${seed}_dataset_X_path-${RPC_DATASET_X_PATH}_selection-method-${selection_method}_model-${model}_joint_optimization-False_numclasses-${numclasses}"
construct_random_config="Random_DO-dataset-${original_dataset}_DO-config-${original_config}_MT-dataset-${mt_dataset}_MT-config-${mt_config}_d-hard-budget-${d_hard_budget}"
construct_full_config="Full_DO-dataset-${original_dataset}_DO-config-${original_config}_MT-dataset-${mt_dataset}_MT-config-${mt_config}"
construct_similarity_config="Similarity_DO-dataset-${original_dataset}_DO-config-${original_config}_MT-dataset-${mt_dataset}_MT-config-${mt_config}_d-hard-budget-${d_hard_budget}"

if [ "$RUN_MYCROFT" = true ]
then
    if [ "$RUN_UNICOM" = true ]
    then
        export CUDA_VISIBLE_DEVICES=$gpu
        cd ${home_dir}/algorithms/unicom/unicom
        torchrun retrieval_generic.py \
        --home_dir=$home_dir \
        --mycroft_base_dir=$mycroft_base_dir \
        --root_hash_config=$root_hash_config \
        --mt_hash_config=$mt_hash_config \
        --do_hash_config=$do_hash_config \
        --unicom_hash_config=$unicom_hash_config \
        --DO_dataset=$original_dataset \
        --DO_config=$original_config \
        --MT_dataset=$mt_dataset \
        --MT_config=$mt_config \
        --top_k=$top_k \
        --gpu=$gpu
    fi

    if [ "$RUN_GRADMATCH" = true ]
    then
        cd ${home_dir}/algorithms/GradMatch/cords/tutorial
        python3 OMP_e2e.py \
        --home_dir=$home_dir \
        --mycroft_base_dir=$mycroft_base_dir \
        --root_hash_config=$root_hash_config \
        --mt_hash_config=$mt_hash_config \
        --do_hash_config=$do_hash_config \
        --gradmatch_hash_config=$gradmatch_hash_config \
        --gpu_id=$gpu \
        --start=$start \
        --end=$end \
        --jump_ckpts=$jump_ckpts \
        --trn_batch_size=$trn_batch_size \
        --val_batch_size=$val_batch_size \
        --tst_batch_size=$tst_batch_size \
        --model_eval_batch_size=$model_eval_batch_size \
        --num_candidates=$num_candidates \
        --select_subset_every=$select_subset_every \
        --per_class=$per_class \
        --numclasses=$numclasses \
        --arch=$model \
        --DO_dataset=$original_dataset \
        --DO_config=$original_config \
        --MT_dataset=$mt_dataset \
        --MT_config=$mt_config \
        --seed=$seed \
        --eval_metric "dhard_sub_acc" \
        --technique_hash_config $construct_random_config
    fi
    
    if [ "$RUN_SIMILARITY" = true ]
    then
        cd ${home_dir}/training/utils
        python3 construct_retrieved_pixel_sim.py \
        --mycroft_base_dir=$mycroft_base_dir \
        --root_hash_config=$root_hash_config \
        --do_hash_config=$do_hash_config \
        --mt_hash_config=$mt_hash_config \
        --num_candidates=$num_candidates \
        --construct_hash_config=$construct_similarity_config \
        --MT_dataset=$mt_dataset \
        --MT_config=$mt_config \
        --DO_dataset=$original_dataset \
        --DO_config=$original_config \
        --per_class_budget=$num_candidates \
        --arch=$model \
        --seed=$seed
    fi

    if [ "$RUN_RPC" = true ] 
    then 
        cd ${home_dir}/algorithms/RPC/
        python3 rpc.py \
        --home_dir=$home_dir \
        --mycroft_base_dir=$mycroft_base_dir \
        --root_hash_config=$root_hash_config \
        --mt_hash_config=$mt_hash_config \
        --do_hash_config=$do_hash_config \
        --rpc_hash_config=$rpc_hash_config \
        --DO_dataset=$original_dataset \
        --DO_config=$original_config \
        --MT_dataset=$mt_dataset \
        --MT_config=$mt_config \
        --gpu_id=$gpu \
        --kernel=$kernel \
        --budget=$budget \
        --block_size=$block_size \
        --rpc_checkpoint_idx=$rpc_checkpoint_idx \
        --dataset_X_path=$RPC_DATASET_X_PATH \
        --selection_method=$selection_method \
        --seed=$seed \
        --model=$model \
        --numclasses=$numclasses
    fi
    if [ "$RUN_RANDOM" = true ]
    then
        # Random should randomly select n samples from each class and share it
        cd ${home_dir}/training/utils
        python3 construct_retrieved_random.py \
        --mycroft_base_dir=$mycroft_base_dir \
        --root_hash_config=$root_hash_config \
        --do_hash_config=$do_hash_config \
        --mt_hash_config=$mt_hash_config \
        --num_candidates=$num_candidates \
        --construct_hash_config=$construct_random_config \
        --MT_dataset=$mt_dataset \
        --MT_config=$mt_config \
        --DO_dataset=$original_dataset \
        --DO_config=$original_config \
        --seed=$seed
    fi

    if [ "$RUN_FULL" = true ]
    then
        cd ${home_dir}/training/utils
        python3 construct_retrieved_full.py \
        --mycroft_base_dir=$mycroft_base_dir \
        --root_hash_config=$root_hash_config \
        --do_hash_config=$do_hash_config \
        --mt_hash_config=$mt_hash_config \
        --num_candidates=$num_candidates \
        --construct_hash_config=$construct_full_config \
        --MT_dataset=$mt_dataset \
        --MT_config=$mt_config \
        --DO_dataset=$original_dataset \
        --DO_config=$original_config \
        --seed=$seed
    fi
fi

#############################################################################################


# Construct D_useful
#############################################################################################

CONSTRUCT_UNICOM=false
CONSTRUCT_GRADMATCH=false
CONSTRUCT_RPC=false

#construct unicom parameters

voting_scheme="Top_k_veto"
retrieve_diff_classes=False
#construct GradMatch parameters
checkpoint_idx=1


# hash configs for constructing d_useful
construct_unicom_config="Unicom_num-candidates-${num_candidates}_d-hard-budget-${d_hard_budget}_voting-scheme-${voting_scheme}_extra-classes-${retrieve_diff_classes}"
construct_gradmatch_config="GradMatch_checkpoint-index-${checkpoint_idx}_d-hard-budget-${d_hard_budget}_extra-classes-possible-${extra_classes_possible}"
construct_rpc_config="RPC_budget-${budget}"

if [ "$CONSTRUCT_D_USEFUL" = true ]
then
    if [ "$CONSTRUCT_UNICOM" = true ]
    then
        cd ${home_dir}/training/utils
        python3 construct_retrieved_unicom.py \
        --mycroft_base_dir=$mycroft_base_dir \
        --root_hash_config=$root_hash_config \
        --mt_hash_config=$mt_hash_config \
        --do_hash_config=$do_hash_config \
        --construct_hash_config=$construct_unicom_config \
        --unicom_hash_config=$unicom_hash_config \
        --DO_dataset=$original_dataset \
        --DO_config=$original_config \
        --MT_dataset=$mt_dataset \
        --MT_config=$mt_config \
        --num_candidates=$num_candidates \
        --d_hard_budget=$d_hard_budget \
        --retrieve_diff_classes=$retrieve_diff_classes \
        --voting_scheme=$voting_scheme \
        --top_k=$top_k \
        --seed=$seed
    fi

    if [ "$CONSTRUCT_GRADMATCH" = true ]
    then
        cd ${home_dir}/training/utils
        python3 construct_retrieved_gradmatch.py \
        --mycroft_base_dir=$mycroft_base_dir \
        --root_hash_config=$root_hash_config \
        --mt_hash_config=$mt_hash_config \
        --do_hash_config=$do_hash_config \
        --construct_hash_config=$construct_gradmatch_config \
        --gradmatch_hash_config=$gradmatch_hash_config \
        --DO_dataset=$original_dataset \
        --DO_config=$original_config \
        --MT_dataset=$mt_dataset \
        --MT_config=$mt_config \
        --checkpoint_idx=$checkpoint_idx \
        --seed=$seed 
    fi

    if [ "$CONSTRUCT_RPC" = true ]
    then
        cd ${home_dir}/training/utils
        python3 construct_retrieved_rpc.py \
        --mycroft_base_dir=$mycroft_base_dir \
        --root_hash_config=$root_hash_config \
        --do_hash_config=$do_hash_config \
        --rpc_hash_config=$rpc_hash_config \
        --construct_hash_config=$construct_rpc_config \
        --DO_dataset=$original_dataset \
        --DO_config=$original_config \
        --seed=$seed
    fi

fi


#############################################################################################



# Train MT Augmented model
#############################################################################################

TRAIN_AUGMENTED_UNICOM=false
TRAIN_AUGMENTED_GRADMATCH=false
TRAIN_AUGMENTED_RPC=false
TRAIN_AUGMENTED_RANDOM=false
TRAIN_AUGMENTED_FULL=false
TRAIN_AUGMENTED_SIMILARITY=true

# MT augmented parameters
batch_size=128  
lr=3e-4   
weight_decay=0.05   
lr_warmup_epochs=3 #not used after CosineAnnealingWarmRestarts
lr_warmup_decay=0.01  #not used after CosineAnnealingWarmRestarts 
scheduler="ReduceLROnPlateau"  # choose 'CosineAnnealingWarmRestarts' or 'WarmupCosine' or 'ReduceLROnPlateau'
optimizer="AdamW"  #choose 'AdamW' or 'SGD'
lr_min=1e-6
lr_restart_epochs=15  # This sets T_0. The LR will restart every 10 epochs.
lr_restart_multiplier=1 # T_mult=1 means the restart cycle length stays constant.
# Parameters for ReduceLROnPlateau
lr_plateau_patience=5
lr_plateau_factor=0.2
lr_plateau_verbose=True
label_smoothing=0.1   
mixup_alpha=0.1  
cutmix_alpha=0   
random_erasing=0   
model_ema=True
epochs=40   
num_eval_epochs=1
resume=False
finetune=False
pretrained=True
freeze_layers=False
seed=$seed
num_classes=10  
new_classifier=True
external_augmentation=True
test_per_class=True
original_dataset=$mt_dataset
original_config=$mt_config
augmented_dataset=$original_dataset
augmented_config=$do_config
model='vit_b_16'
trainer_type="MT_Augmented"
LOAD_BASELINE_CKPT=false 

if [ "$scheduler" = "WarmupCosine" ]; then
    # Hash configuration for Warmup + Cosine Annealing scheduler
    mt_hash_config="${trainer_type}_${original_dataset}_${original_config}_${model}_scheduler-${scheduler}_pretrained-${pretrained}_freeze-layers-${freeze_layers}_lr-${lr}_lr-warmup-epochs-${lr_warmup_epochs}_lr-warmup-decay-${lr_warmup_decay}_batch_size-${batch_size}_lr_min-${lr_min}_label-smoothing-${label_smoothing}_mixup-alpha-${mixup_alpha}_cutmix_alpha-${cutmix_alpha}_random-erasing-${random_erasing}_model-ema-${model_ema}_weight_decay-${weight_decay}_epochs-${epochs}_seed-${seed}_resume-${resume}"
    # Command-line arguments for this scheduler
    SCHEDULER_ARGS="--scheduler=$scheduler --lr_warmup_epochs=$lr_warmup_epochs --lr_warmup_decay=$lr_warmup_decay"

elif [ "$scheduler" = "CosineAnnealingWarmRestarts" ]; then
    # Hash configuration for Cosine Annealing with Warm Restarts scheduler
    mt_hash_config="${trainer_type}_${original_dataset}_${original_config}_${model}_scheduler-${scheduler}_pretrained-${pretrained}_freeze-layers-${freeze_layers}_lr-${lr}_lr_restart_epochs-${lr_restart_epochs}_lr_restart_multiplier-${lr_restart_multiplier}_batch_size-${batch_size}_lr_min-${lr_min}_label-smoothing-${label_smoothing}_mixup-alpha-${mixup_alpha}_cutmix_alpha-${cutmix_alpha}_random-erasing-${random_erasing}_model-ema-${model_ema}_weight_decay-${weight_decay}_epochs-${epochs}_seed-${seed}_resume-${resume}"
    # Command-line arguments for this scheduler
    SCHEDULER_ARGS="--scheduler=$scheduler --lr_restart_epochs=$lr_restart_epochs --lr_restart_multiplier=$lr_restart_multiplier"

elif [ "$scheduler" = "ReduceLROnPlateau" ]; then
    # Hash configuration for ReduceLROnPlateau scheduler
    mt_hash_config="${trainer_type}_${original_dataset}_${original_config}_${model}_scheduler-${scheduler}_pretrained-${pretrained}_freeze-layers-${freeze_layers}_lr-${lr}_patience-${lr_plateau_patience}_factor-${lr_plateau_factor}_batch_size-${batch_size}_label-smoothing-${label_smoothing}_mixup-alpha-${mixup_alpha}_cutmix_alpha-${cutmix_alpha}_random-erasing-${random_erasing}_model-ema-${model_ema}_weight_decay-${weight_decay}_epochs-${epochs}_seed-${seed}"
    # Command-line arguments for this scheduler
    SCHEDULER_ARGS="--scheduler=$scheduler --lr_plateau_patience=$lr_plateau_patience --lr_plateau_factor=$lr_plateau_factor --lr_plateau_verbose=$lr_plateau_verbose"
fi

config_save_path="${reports_dir}/seed_${seed}_mt_augmented_hash_config.txt"
echo "${mt_hash_config}" > "$config_save_path"
echo "Saved MT Augmented config string to $config_save_path"

if [ "$TRAIN_MT_AUGMENTED" = true ]
then
    if [ "$TRAIN_AUGMENTED_UNICOM" = true ]
    then
        cd ${home_dir}/training
        python3 train_mt.py \
        --gpu=$gpu \
        --mycroft_base_dir=$mycroft_base_dir \
        --root_hash_config=$root_hash_config \
        --mt_hash_config=$mt_hash_config \
        --mt_hash_ft_resume_config=$mt_hash_ft_resume_config \
        --do_hash_config=$do_hash_config \
        --do_augmented_hash_config=$unicom_hash_config \
        --do_augmented_construct_hash_config=$construct_unicom_config \
        --augmentation_technique=Unicom \
        --epochs=$epochs \
        --num_eval_epochs=$num_eval_epochs \
        --arch=$model \
        --batch_size=$batch_size \
        --lr=$lr \
        $SCHEDULER_ARGS \
        --optimizer=$optimizer \
        --weight_decay=$weight_decay \
        --lr_min=$lr_min \
        --label_smoothing=$label_smoothing \
        --mixup_alpha=$mixup_alpha \
        --cutmix_alpha=$cutmix_alpha \
        --random_erasing=$random_erasing \
        --model_ema=$model_ema \
        --resume=$resume \
        --pretrained=$pretrained \
        --freeze_layers=$freeze_layers \
        --seed=$seed \
        --num_classes=$num_classes \
        --new_classifier=$new_classifier \
        --external_augmentation=$external_augmentation \
        --test_per_class=$test_per_class \
        --original_dataset=$original_dataset \
        --original_config=$original_config \
        --augmented_dataset=$augmented_dataset \
        --augmented_config=$augmented_config \
        --trainer_type=$trainer_type \
        --finetune=$finetune \
        --load_baseline_ckpt=$LOAD_BASELINE_CKPT \
        --thrash_classes="$THRASH_CLASSES"
    fi

    if [ "$TRAIN_AUGMENTED_GRADMATCH" = true ]
    then
        cd ${home_dir}/training
        python3 train_mt.py \
        --gpu=$gpu \
        --mycroft_base_dir=$mycroft_base_dir \
        --root_hash_config=$root_hash_config \
        --do_hash_config=$do_hash_config \
        --mt_hash_config=$mt_hash_config \
        --mt_hash_ft_resume_config=$mt_hash_ft_resume_config \
        --do_augmented_hash_config=$gradmatch_hash_config \
        --do_augmented_construct_hash_config=$construct_gradmatch_config \
        --augmentation_technique=GradMatch \
        --epochs=$epochs \
        --num_eval_epochs=$num_eval_epochs \
        --arch=$model \
        --batch_size=$batch_size \
        --lr=$lr \
        $SCHEDULER_ARGS \
        --optimizer=$optimizer \
        --weight_decay=$weight_decay \
        --lr_min=$lr_min \
        --label_smoothing=$label_smoothing \
        --mixup_alpha=$mixup_alpha \
        --cutmix_alpha=$cutmix_alpha \
        --random_erasing=$random_erasing \
        --model_ema=$model_ema \
        --resume=$resume \
        --pretrained=$pretrained \
        --freeze_layers=$freeze_layers \
        --seed=$seed \
        --num_classes=$num_classes \
        --new_classifier=$new_classifier \
        --external_augmentation=$external_augmentation \
        --test_per_class=$test_per_class \
        --original_dataset=$original_dataset \
        --original_config=$original_config \
        --augmented_dataset=$augmented_dataset \
        --augmented_config=$augmented_config \
        --trainer_type=$trainer_type \
        --finetune=$finetune \
        --load_baseline_ckpt=$LOAD_BASELINE_CKPT \
        --thrash_classes="$THRASH_CLASSES"
    fi

    if [ "$TRAIN_AUGMENTED_RPC" = true ]
    then
        cd ${home_dir}/training
        python3 train_mt.py \
        --gpu=$gpu \
        --mycroft_base_dir=$mycroft_base_dir \
        --root_hash_config=$root_hash_config \
        --do_hash_config=$do_hash_config \
        --mt_hash_config=$mt_hash_config \
        --mt_hash_ft_resume_config=$mt_hash_ft_resume_config \
        --do_augmented_hash_config=$rpc_hash_config \
        --do_augmented_construct_hash_config=$construct_rpc_config \
        --augmentation_technique=RPC \
        --epochs=$epochs \
        --num_eval_epochs=$num_eval_epochs \
        --arch=$model \
        --batch_size=$batch_size \
        --lr=$lr \
        $SCHEDULER_ARGS \
        --optimizer=$optimizer \
        --weight_decay=$weight_decay \
        --lr_min=$lr_min \
        --label_smoothing=$label_smoothing \
        --mixup_alpha=$mixup_alpha \
        --cutmix_alpha=$cutmix_alpha \
        --random_erasing=$random_erasing \
        --model_ema=$model_ema \
        --resume=$resume \
        --pretrained=$pretrained \
        --freeze_layers=$freeze_layers \
        --seed=$seed \
        --num_classes=$num_classes \
        --new_classifier=$new_classifier \
        --external_augmentation=$external_augmentation \
        --test_per_class=$test_per_class \
        --original_dataset=$original_dataset \
        --original_config=$original_config \
        --augmented_dataset=$augmented_dataset \
        --augmented_config=$augmented_config \
        --trainer_type=$trainer_type \
        --finetune=$finetune \
        --load_baseline_ckpt=$LOAD_BASELINE_CKPT \
        --thrash_classes="$THRASH_CLASSES"
    fi

    if [ "$TRAIN_AUGMENTED_RANDOM" = true ]
    then
        cd ${home_dir}/training
        python3 train_mt.py \
        --gpu=$gpu \
        --mycroft_base_dir=$mycroft_base_dir \
        --root_hash_config=$root_hash_config \
        --do_hash_config=$do_hash_config \
        --mt_hash_config=$mt_hash_config \
        --mt_hash_ft_resume_config=$mt_hash_ft_resume_config \
        --do_augmented_hash_config=$construct_random_config \
        --do_augmented_construct_hash_config=$construct_random_config \
        --augmentation_technique=Random \
        --epochs=$epochs \
        --num_eval_epochs=$num_eval_epochs \
        --arch=$model \
        --batch_size=$batch_size \
        --lr=$lr \
        $SCHEDULER_ARGS \
        --optimizer=$optimizer \
        --weight_decay=$weight_decay \
        --lr_min=$lr_min \
        --label_smoothing=$label_smoothing \
        --mixup_alpha=$mixup_alpha \
        --cutmix_alpha=$cutmix_alpha \
        --random_erasing=$random_erasing \
        --model_ema=$model_ema \
        --resume=$resume \
        --pretrained=$pretrained \
        --freeze_layers=$freeze_layers \
        --seed=$seed \
        --num_classes=$num_classes \
        --new_classifier=$new_classifier \
        --external_augmentation=$external_augmentation \
        --test_per_class=$test_per_class \
        --original_dataset=$original_dataset \
        --original_config=$original_config \
        --augmented_dataset=$augmented_dataset \
        --augmented_config=$augmented_config \
        --trainer_type=$trainer_type \
        --finetune=$finetune \
        --load_baseline_ckpt=$LOAD_BASELINE_CKPT \
        --thrash_classes="$THRASH_CLASSES"
    fi

    if [ "$TRAIN_AUGMENTED_SIMILARITY" = true ]
    then
        cd ${home_dir}/training
        python3 train_mt.py \
        --gpu=$gpu \
        --mycroft_base_dir=$mycroft_base_dir \
        --root_hash_config=$root_hash_config \
        --do_hash_config=$do_hash_config \
        --mt_hash_config=$mt_hash_config \
        --mt_hash_ft_resume_config=$mt_hash_ft_resume_config \
        --do_augmented_hash_config=$construct_similarity_config \
        --do_augmented_construct_hash_config=$construct_similarity_config \
        --augmentation_technique=Similarity \
        --epochs=$epochs \
        --num_eval_epochs=$num_eval_epochs \
        --arch=$model \
        --batch_size=$batch_size \
        --lr=$lr \
        $SCHEDULER_ARGS \
        --optimizer=$optimizer \
        --weight_decay=$weight_decay \
        --lr_min=$lr_min \
        --label_smoothing=$label_smoothing \
        --mixup_alpha=$mixup_alpha \
        --cutmix_alpha=$cutmix_alpha \
        --random_erasing=$random_erasing \
        --model_ema=$model_ema \
        --resume=$resume \
        --pretrained=$pretrained \
        --freeze_layers=$freeze_layers \
        --seed=$seed \
        --num_classes=$num_classes \
        --new_classifier=$new_classifier \
        --external_augmentation=$external_augmentation \
        --test_per_class=$test_per_class \
        --original_dataset=$original_dataset \
        --original_config=$original_config \
        --augmented_dataset=$augmented_dataset \
        --augmented_config=$augmented_config \
        --trainer_type=$trainer_type \
        --finetune=$finetune \
        --load_baseline_ckpt=$LOAD_BASELINE_CKPT \
        --thrash_classes="$THRASH_CLASSES"
    fi

    if [ "$TRAIN_AUGMENTED_FULL" = true ]
    then
        cd ${home_dir}/training
        python3 train_mt.py \
        --gpu=$gpu \
        --mycroft_base_dir=$mycroft_base_dir \
        --root_hash_config=$root_hash_config \
        --mt_hash_config=$mt_hash_config \
        --mt_hash_ft_resume_config=$mt_hash_ft_resume_config \
        --do_hash_config=$do_hash_config \
        --do_augmented_hash_config=$construct_full_config \
        --do_augmented_construct_hash_config=$construct_full_config \
        --augmentation_technique=Full \
        --epochs=$epochs \
        --num_eval_epochs=$num_eval_epochs \
        --arch=$model \
        --batch_size=$batch_size \
        --lr=$lr \
        $SCHEDULER_ARGS \
        --optimizer=$optimizer \
        --weight_decay=$weight_decay \
        --lr_min=$lr_min \
        --label_smoothing=$label_smoothing \
        --mixup_alpha=$mixup_alpha \
        --cutmix_alpha=$cutmix_alpha \
        --random_erasing=$random_erasing \
        --model_ema=$model_ema \
        --resume=$resume \
        --pretrained=$pretrained \
        --freeze_layers=$freeze_layers \
        --seed=$seed \
        --num_classes=$num_classes \
        --new_classifier=$new_classifier \
        --external_augmentation=$external_augmentation \
        --test_per_class=$test_per_class \
        --original_dataset=$original_dataset \
        --original_config=$original_config \
        --augmented_dataset=$augmented_dataset \
        --augmented_config=$augmented_config \
        --trainer_type=$trainer_type \
        --finetune=$finetune \
        --load_baseline_ckpt=$LOAD_BASELINE_CKPT \
        --thrash_classes="$THRASH_CLASSES"
    fi

fi
#############################################################################################

if [ "$GENERATE_REPORT" = true ]
then 
    # FINAL STEP: Aggregate all results into a single CSV file
    #############################################################################################
    echo "============================================================"
    echo "AGGREGATING ALL RESULTS FOR SEED $seed"
    echo "============================================================"
    cd ${home_dir}/training/utils

    # --- DYNAMICALLY SET TECHNIQUE FOR REPORTING ---
    if [ "$TRAIN_AUGMENTED_UNICOM" = true ]; then
        AUG_TECHNIQUE="Unicom"
        TECHNIQUE_HASH_CONFIG="$unicom_hash_config"
        CONSTRUCT_HASH_CONFIG="$construct_unicom_config"
    elif [ "$TRAIN_AUGMENTED_GRADMATCH" = true ]; then
        AUG_TECHNIQUE="GradMatch"
        TECHNIQUE_HASH_CONFIG="$gradmatch_hash_config"
        CONSTRUCT_HASH_CONFIG="$construct_gradmatch_config"
    elif [ "$TRAIN_AUGMENTED_RPC" = true ]; then
        AUG_TECHNIQUE="RPC"
        TECHNIQUE_HASH_CONFIG="$rpc_hash_config"
        CONSTRUCT_HASH_CONFIG="$construct_rpc_config"
    elif [ "$TRAIN_AUGMENTED_RANDOM" = true ]; then
        AUG_TECHNIQUE="Random"
        TECHNIQUE_HASH_CONFIG="$construct_random_config" # Random uses the same hash for both
        CONSTRUCT_HASH_CONFIG="$construct_random_config"
    elif [ "$TRAIN_AUGMENTED_SIMILARITY" = true ]; then
        AUG_TECHNIQUE="Similarity"
        TECHNIQUE_HASH_CONFIG="$construct_similarity_config" # Similarity uses the same hash for both
        CONSTRUCT_HASH_CONFIG="$construct_similarity_config"
    elif [ "$TRAIN_AUGMENTED_FULL" = true ]; then
        AUG_TECHNIQUE="Full"
        TECHNIQUE_HASH_CONFIG="$construct_full_config" # Full uses the same hash for both
        CONSTRUCT_HASH_CONFIG="$construct_full_config"
    else
        echo "WARNING: No MT_Augmented technique was trained. Report may be incomplete."
        AUG_TECHNIQUE="Unknown"
        TECHNIQUE_HASH_CONFIG="N/A"
        CONSTRUCT_HASH_CONFIG="N/A"
    fi
    # --------------------------------------------------------------------

    # This updated call passes the dynamic technique variables to the report generator.
    python3 generate_report.py \
        --seed=$seed \
        --mycroft_base_dir=$mycroft_base_dir \
        --root_hash_config="$root_hash_config" \
        --mt_baseline_config_file="${reports_dir}/seed_${seed}_mt_baseline_hash_config.txt" \
        --do_baseline_config_file="${reports_dir}/seed_${seed}_do_baseline_hash_config.txt" \
        --mt_augmented_config_file="${reports_dir}/seed_${seed}_mt_augmented_hash_config.txt" \
        --do_hash_config_unhashed="$do_hash_config" \
        --do_dataset="$do_dataset" \
        --do_config="$do_config" \
        --augmentation_technique="$AUG_TECHNIQUE" \
        --technique_hash_config="$TECHNIQUE_HASH_CONFIG" \
        --construct_hash_config="$CONSTRUCT_HASH_CONFIG" \
        --thrash_classes="$THRASH_CLASSES" 
fi
#############################################################################################

# THE END