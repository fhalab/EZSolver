#!/bin/sh

# ---- Data & model paths ----

export LOAD_FROM="../EZSolver_assets/checkpoints/EZFlow.pt"

export TEST_FILE=${TEST_FILE:="$PWD/data/EZFlow/EZFlow/test.txt"}
export RESULT_PATH=${RESULT_PATH:="$PWD/EZFlow_results/"}

export EXAM_MODE=False
export TARGET_INDEX=0

# ---- Batch & sample control ----

export SAMPLE_SIZE=${SAMPLE_SIZE:=200} 
export SIGMA=${SIGMA:=0.08}

# ---- Model configuration (required by settings.Args) ----
export EMB_DIM=${EMB_DIM:=256}
export RBF_HIGH=${RBF_HIGH:=12.0}
export RBF_LOW=${RBF_LOW:=0.0}
export RBF_GAP=${RBF_GAP:=0.1}
export DATA_NAME=${DATA_NAME:="ezflow"}
export TEST_BATCH_SIZE=${TEST_BATCH_SIZE:=4096}

# ---- Distributed/compute settings (single GPU default) ----
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:=0}
export NUM_GPUS_PER_NODE=${NUM_GPUS_PER_NODE:=1}
export NUM_WORKERS=${NUM_WORKERS:=4}
export NUM_NODES=${NUM_NODES:=1}
export NODE_RANK=${NODE_RANK:=0}
export MASTER_ADDR=${MASTER_ADDR:=localhost}
export MASTER_PORT=${MASTER_PORT:=54321}

# ---- CUDA Memory Management ----
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128

# torchrun will forward env vars to eval.py
torchrun \
  --node_rank="$NODE_RANK" \
  --nnodes="$NUM_NODES"\
  --nproc_per_node="$NUM_GPUS_PER_NODE" \
  --rdzv-id=457 \
  --rdzv-backend=c10d \
  --rdzv-endpoint="$MASTER_ADDR:$MASTER_PORT" \
    EZFlow.py
    