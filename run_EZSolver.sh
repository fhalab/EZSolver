#!/bin/sh

export LOAD_FROM=${LOAD_FROM:="$PWD/../EZSolver_assets/checkpoints/EZFlow.pt"} 
export REACTIONS=${REACTIONS:=$PWD/data/EZSolver/EZSolver_test.json}
export MECHANISM_RESULTS=${MECHANISM_RESULTS:=$PWD/EZSolver_results/20.json}
export DATA_NAME=${DATA_NAME:="ezsolver"}

export BIDIRECTIONAL=${BIDIRECTIONAL:=True} 
export FILTER_2D=${FILTER_2D:=True}
export FILTER_CHEM=${FILTER_CHEM:=True}

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:=1}
export MASTER_PORT=${MASTER_PORT:=54301}
export SAMPLE_SIZE=${SAMPLE_SIZE:=20}  
export BEAM_SIZE=${BEAM_SIZE:=10}
export MAX_DEPTH=${MAX_DEPTH:=4}


# Same as run_eval.sh 
export TEST_BATCH_SIZE=${TEST_BATCH_SIZE:=4096} 
export EMB_DIM=${EMB_DIM:=256}
export SIGMA=${SIGMA:=0.08}
export RBF_HIGH=${RBF_HIGH:=12.0}
export RBF_LOW=${RBF_LOW:=0.0}
export RBF_GAP=${RBF_GAP:=0.1}
export NUM_GPUS_PER_NODE=${NUM_GPUS_PER_NODE:=1}
export NUM_WORKERS=${NUM_WORKERS:=4}
export NUM_NODES=${NUM_NODES:=1}
export NODE_RANK=${NODE_RANK:=0}
export MASTER_ADDR=${MASTER_ADDR:=localhost}


# ---- CUDA Memory Management ----
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128
python EZSolver.py