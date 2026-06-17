#!/bin/sh

# Data
export LOAD_FROM="../EZMechsolve_assets/checkpoints/flower_new_dataset/best_large_hyperparam/model.2880000_95.pt"
export TRAIN_FILE=$PWD/data/EZFlow/EZFlow/train_exo.txt
export VAL_FILE=$PWD/data/EZFlow/EZFlow/val_exo.txt
export MODEL_PATH=$PWD/../EZSolver_assets/checkpoints
export NUM_TRAIN_SAMPLES=960
export NUM_VAL_SAMPLES=95
export SAMPLE_SIZE=16

# Batch/iteration control
export LOG_ITER=100
export EPOCH=1000
export SAVE_ITER=100     
export INF_ITER=100

# Model/optimizer hyperparameters
export LR=1e-5
export WARMUP_STEPS=2500  
export DROPOUT=0.1
export WEIGHT_DECAY=1e-4      
export CLIP_NORM=200.0  
# focal weights
export C_WEIGHT=0.8      # higher weight on active DOFs


# Model configuration (must be provided)
export EMB_DIM=256
export SIGMA=0.05
export RBF_HIGH=12.0
export RBF_LOW=0.0
export RBF_GAP=0.1
export DATA_NAME=lr${LR}_cw${C_WEIGHT}
export EXP_NAME=${NUM_TRAIN_SAMPLES}

# Distributed/compute settings (single GPU default)
export CUDA_VISIBLE_DEVICES=1
export NUM_GPUS_PER_NODE=${NUM_GPUS_PER_NODE:=1}
export NUM_WORKERS=${NUM_WORKERS:=4}
export NUM_NODES=${NUM_NODES:=1}
export NODE_RANK=${NODE_RANK:=0}
export MASTER_ADDR=${MASTER_ADDR:=localhost}
export MASTER_PORT=29502

export USE_WANDB=False

# Launch training
torchrun \
  --node_rank="$NODE_RANK" \
  --nnodes="$NUM_NODES"\
  --nproc_per_node="$NUM_GPUS_PER_NODE" \
  --rdzv-id=456 \
  --rdzv-backend=c10d \
  --rdzv-endpoint="$MASTER_ADDR:$MASTER_PORT" \
    train.py
