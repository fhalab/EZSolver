import os
import sys
import datetime
import logging
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
from settings import Args
from model.attn_encoder import AttnEncoderXL
from model.flow_matching import ConditionalFlowMatcher
from utils.data_utils import ReactionDataset
from utils.train_utils import log_rank_0, setup_logger, log_args, set_seed
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler

#torch.serialization.add_safe_globals([Args])
torch.set_printoptions(precision=4, profile="full", sci_mode=False, linewidth=10000)
np.set_printoptions(threshold=sys.maxsize, precision=4, suppress=True, linewidth=500)


def init_dist(args):
    """Initialize distributed process group (matching train.py)."""
    if args.local_rank != -1:
        dist.init_process_group(backend=args.backend,
                                init_method='env://',
                                timeout=datetime.timedelta(minutes=10))
        torch.cuda.set_device(args.local_rank)
        torch.backends.cudnn.benchmark = False

    if dist.is_initialized():
        logging.info(f"Device rank: {dist.get_rank()}")
        sys.stdout.flush()


def init_model(args):
    """Load model and flow from checkpoint, wrap with DDP if distributed (matching train.py)."""
    state = {}
    if args.load_from:
        log_rank_0(f"Loading checkpoint from {args.load_from}")
        state = torch.load(args.load_from, map_location=torch.device("cpu"))
        pretrain_args = state["args"]
        pretrain_args.local_rank = args.local_rank

        graph_attn_model = AttnEncoderXL(pretrain_args)
        pretrain_state_dict = state["state_dict"]
        pretrain_state_dict = {k.replace("module.", ""): v for k, v in pretrain_state_dict.items()}
        graph_attn_model.load_state_dict(pretrain_state_dict)
        log_rank_0("Loaded pretrained model state_dict.")
        flow_model = ConditionalFlowMatcher(pretrain_args)
    else:
        raise ValueError("args.load_from must be specified for evaluation")

    graph_attn_model.to(args.device)
    flow_model.to(args.device)
    if args.local_rank != -1:
        graph_attn_model = DDP(
            graph_attn_model,
            device_ids=[args.local_rank],
            output_device=args.local_rank
        )
        log_rank_0("DDP setup finished")

    graph_attn_model.eval()
    return graph_attn_model, flow_model, state


def init_loader(args, dataset, batch_size: int, bucket_size: int = 1000,
                shuffle: bool = False, epoch: int = None, use_sort: bool = True):
    """Loader setup matching train.py with DistributedSampler support."""
    if use_sort:
        dataset.sort()
    if shuffle:
        dataset.shuffle_in_bucket(bucket_size=bucket_size)
    dataset.batch(
        batch_type=args.batch_type,
        batch_size=batch_size
    )

    if args.local_rank != -1:
        sampler = DistributedSampler(dataset, shuffle=shuffle)
        if epoch is not None:
            sampler.set_epoch(epoch)
    else:
        sampler = RandomSampler(dataset) if shuffle else SequentialSampler(dataset)

    loader = DataLoader(
        dataset=dataset,
        batch_size=1,
        sampler=sampler,
        num_workers=args.num_workers,
        collate_fn=lambda _batch: _batch[0],
        pin_memory=True
    )
    return loader


def compute_topk_accuracy(metrics, sample_size: int):
    metrics = np.array(metrics)
    if metrics.size == 0:
        return 0.0, []

    # Average top-k accuracy: as long as at least one prediction is correct, it is counted as 100%
    bool_success = metrics[:, 0].astype(bool)  # Whether each reaction has at least one correct prediction
    overall_acc = float(np.mean(bool_success))  # Ratio of successful reactions to total reactions
    success_list = bool_success.astype(int).tolist()  # Convert to a list of 0/1

    return overall_acc, success_list


def main(args):
    """Main evaluation loop matching train.py structure."""
    set_seed(args.seed)
    # Force GPU usage for distributed training; fall back to CPU if unavailable
    if torch.cuda.is_available():
        args.device = torch.device("cuda")
    else:
        log_rank_0("WARNING: CUDA not available, falling back to CPU (evaluation will be slow)")
        args.device = torch.device("cpu")
    device = args.device
    log_rank_0(f"Using device: {args.device}")

    init_dist(args)
    log_args(args, 'evaluation')

    # Read test data
    log_rank_0(f"Loading test data from {args.test_path}")
    with open(args.test_path, 'r') as f:
        test_smiles_list = f.readlines()
    
    # Use num_test_samples if provided
    if hasattr(args, 'num_test_samples') and args.num_test_samples:
        test_smiles_list = test_smiles_list[:args.num_test_samples]
    
    if args.exam_mode:
        log_rank_0(f'Exam mode on, target index: {args.target_index}')
        test_smiles_list = [test_smiles_list[args.target_index]]
    else:
        log_rank_0(f"Number of test samples: {len(test_smiles_list)}")

    test_dataset = ReactionDataset(args, test_smiles_list)

    # Build loader
    val_loader = init_loader(
        args,
        test_dataset,
        batch_size=args.test_batch_size,
        shuffle=False,
        epoch=0,
    )
    val_count = len(test_smiles_list)

    # Load model + flow
    model, flow, state = init_model(args)

    from utils.predict_utils import get_predictions

    if args.exam_mode:
        exo_smi = get_predictions(args, model, flow, val_loader, val_count, dir="exo", exam_mode=args.exam_mode)
        endo_smi = get_predictions(args, model, flow, val_loader, val_count, dir="endo", exam_mode=args.exam_mode)
        print(f'exo pred: {exo_smi}')
        print(f'endo pred: {endo_smi}')
        return exo_smi, endo_smi

    # Exo metrics
    log_rank_0("Running standard flow (exo) evaluation...")
    metrics_fwd = get_predictions(args, model, flow, val_loader, val_count, dir="exo")
    if not dist.is_initialized() or dist.get_rank() == 0:
        topk_fwd, success_list_fwd = compute_topk_accuracy(metrics_fwd, args.sample_size)
        successful_count_fwd = sum(success_list_fwd)
        log_rank_0(f"Average Top-k accuracy (exo): {successful_count_fwd}/{len(success_list_fwd)} = {topk_fwd * 100:.2f}%")

    # Endo metrics
    log_rank_0("Running inverse flow (endo) evaluation...")
    metrics_bwd = get_predictions(args, model, flow, val_loader, val_count, dir="endo")
    if not dist.is_initialized() or dist.get_rank() == 0:
        topk_bwd, success_list_bwd = compute_topk_accuracy(metrics_bwd, args.sample_size)
        successful_count_bwd = sum(success_list_bwd)
        log_rank_0(f"Average Top-k accuracy (endo): {successful_count_bwd}/{len(success_list_bwd)} = {topk_bwd * 100:.2f}%")
        
        
    output_dir = args.result_path if hasattr(args, 'result_path') and args.result_path else "./results"
    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, f"{args.sample_size}_prediction.txt")
    total_count = len(success_list_fwd)
    fwd_bwd_both = sum(1 for f, b in zip(success_list_fwd, success_list_bwd) if f == 1 and b == 1)
    fwd_only = sum(1 for f, b in zip(success_list_fwd, success_list_bwd) if f == 1 and b == 0)
    bwd_only = sum(1 for f, b in zip(success_list_fwd, success_list_bwd) if f == 0 and b == 1)
    neither = sum(1 for f, b in zip(success_list_fwd, success_list_bwd) if f == 0 and b == 0)
    
    with open(output_file, 'w') as f:
        f.write("Reaction prediction success log\n")
        f.write(f"Total reactions: {total_count}\n")
        f.write(f"Exo successful: {successful_count_fwd}\n")
        f.write(f"Endo successful: {successful_count_bwd}\n")
        f.write(f"Sample size (per reaction): {args.sample_size}\n")
        f.write(f"\nExo accuracy: {topk_fwd * 100:.2f}%\n")
        f.write(f"Endo accuracy: {topk_bwd * 100:.2f}%\n")
        f.write(f"\nBoth directions successful: {fwd_bwd_both}\n")
        f.write(f"Exo only: {fwd_only}\n")
        f.write(f"Endo only: {bwd_only}\n")
        f.write(f"Neither direction: {neither}\n")
        f.write("\n" + "="*70 + "\n")
        f.write("Reaction Index | Exo (1=Yes, 0=No) | Endo (1=Yes, 0=No)\n")
        f.write("="*70 + "\n")
        for idx in range(total_count):
            f.write(f"{idx:6d}         | {success_list_fwd[idx]:20d} | {success_list_bwd[idx]:20d}\n")
    log_rank_0(f"Prediction success log saved to: {output_file}")

    if args.local_rank != -1:
        dist.barrier()

    log_rank_0("Evaluation finished")

    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    args = Args
    logger = setup_logger(args, "ezflow")
    args.local_rank = int(os.environ["LOCAL_RANK"]) if os.environ.get("LOCAL_RANK") else -1
    try:
        main(args)
    except Exception as e:
        log_rank_0(f"Detected error during evaluation: {e}")
        if dist.is_initialized():
            dist.destroy_process_group()
        raise e
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
            log_rank_0("Successfully cleaned up process group.")
