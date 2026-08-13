import os
import time
import datetime
import random
import torch
import numpy as np
from rdkit import Chem
import torch.distributed as dist
from train import init_model, init_loader
from settings import Args
from collections import defaultdict
import copy
import json
from utils.data_utils import ReactionDataset, BEmatrix_to_mol, get_BE_matrix, get_aa_list, get_chiral_changed_atoms, get_atom_type, preprocess
from utils.train_utils import log_rank_0, setup_logger, log_args, set_seed
from utils.predict_utils import predict_pathway, custom_round
from utils.physical_filters import evaluate_chemistry,find_radical, octet, check_biochemical_charge_sanity

ps = Chem.SmilesParserParams()
ps.removeHs = False
ps.sanitize = True

def clean(smi):
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return smi
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    mol = Chem.RemoveHs(mol)
    return Chem.MolToSmiles(mol, isomericSmiles=False, kekuleSmiles=False)

def standardize_smiles(mol):
    return Chem.MolToSmiles(mol, isomericSmiles=False, allHsExplicit=True)

def standardize_clean(smi):
    mol = Chem.MolFromSmiles(smi, ps)
    smi = standardize_smiles(mol)
    return clean(smi)

def get_masks(r_matrix, p_matrix, atom_types, aa_report, chiral_tensor, k_hops=3, core_weight=100.0):
    N = r_matrix.shape[0]
    device = r_matrix.device

    # 1. Identify different atom groups
    is_non_aa = (aa_report == 0).float()
    is_aa = (aa_report > 0).float()
    
    # Heteroatoms: not C (atomic number 6) and not H (atomic number 1)
    is_hetero = ((atom_types != 1) & (atom_types != 6)).float()
    is_aa_hetero = is_aa * is_hetero

    non_aa_keep_mask_2d = torch.outer(is_non_aa, is_non_aa)
    
    is_hydrogen = (atom_types == 1).float() # [N]
    is_heavy = (atom_types > 1).float()     # [N]

    # 2. Find the "Core" atoms where reactions actually take place
    raw_diff = (r_matrix != p_matrix).float()
    heavy_heavy_mask = torch.outer(is_heavy, is_heavy)
    core_diff = raw_diff * heavy_heavy_mask
    bond_changed_atoms = (core_diff.sum(dim=1) > 0).float() # [N]

    chiral_changed_heavy_atoms = chiral_tensor * is_heavy   # [N]

    combined_core = (bond_changed_atoms + chiral_changed_heavy_atoms > 0).float()
    core_indices = combined_core.unsqueeze(1) # [N, 1]
    
    # 🌟 Added: Create a 2D "pure core" mask (interaction is 1 only between core atoms)
    core_mask_2d = torch.outer(combined_core, combined_core)
    
    # 3. Expand Active Zone through k_hops (including surrounding environment)
    adj = (r_matrix > 0).float() + torch.eye(N, device=device)
    
    active_zone = core_indices.clone()
    for _ in range(k_hops):
        active_zone = torch.matmul(adj, active_zone)
        
    is_active_scaffold = (active_zone > 0).squeeze() # [N]

    connected_to_active = torch.matmul(adj, is_active_scaffold.float().unsqueeze(1)).squeeze()
    is_active_h = is_hydrogen * (connected_to_active > 0).float()
    
    final_active_atoms = (is_active_scaffold + is_active_h) > 0
    
    # 4. Calculate final Active Mask
    # Give base weight first (1.0)
    active_mask = torch.outer(final_active_atoms.float(), final_active_atoms.float())
    
    # Calculate interactions between Active atoms and AA heteroatoms
    active_aa_hetero = torch.outer(final_active_atoms.float(), is_aa_hetero)
    aa_hetero_active = torch.outer(is_aa_hetero, final_active_atoms.float())
    
    # Merge all active zones
    active_mask = active_mask + active_aa_hetero + aa_hetero_active
    active_mask = (active_mask > 0).float() # Set values greater than 0 to 1
    
    # 🌟 Added: overlay extra weight (core_weight)
    connected_to_core = torch.matmul(adj, combined_core.unsqueeze(1)).squeeze()
    core_h = is_hydrogen * (connected_to_core > 0).float()
    
    core_with_h = (combined_core + core_h > 0).float()
    
    core_h_aa_hetero = torch.outer(core_with_h, is_aa_hetero)
    aa_hetero_core_h = torch.outer(is_aa_hetero, core_with_h)
    
    reward_zone = (core_mask_2d + core_h_aa_hetero + aa_hetero_core_h > 0).float()
    
    active_mask = active_mask + (reward_zone * (core_weight - 1.0))
    
    # 5. Calculate Frozen Mask (parts not involved in reaction)
    frozen_atom_mask = ~final_active_atoms
    
    frozen_mask_row = torch.outer(frozen_atom_mask.float(), torch.ones(N, device=device))
    frozen_mask_col = torch.outer(torch.ones(N, device=device), frozen_atom_mask.float())
    frozen_mask = (frozen_mask_row + frozen_mask_col).bool().float()
    
    frozen_mask = frozen_mask * (1.0 - (active_mask > 0).float())

    # 6. Apply Amino Acid filter
    active_keep_mask = (non_aa_keep_mask_2d + active_aa_hetero + aa_hetero_active > 0).float()
    aa_self_mask = torch.outer(is_aa, is_aa).float()
    active_keep_mask = active_keep_mask * (1.0 - aa_self_mask)
    
    active_mask = active_mask * active_keep_mask
    frozen_mask = frozen_mask * non_aa_keep_mask_2d
    
    return active_mask, frozen_mask, frozen_atom_mask

def rank_mechfind_report(
    report, 
    reactant_matrix, 
    product_matrix, 
    active_mask, 
    frozen_mask, 
    weights={'frozen': 100, 'active': 1.0}
):
    device = reactant_matrix.device
    candidates_list = []

    for smi, data in report.items():
        count = data[0]
        matrix_np = data[1]
        
        candidate_matrix = torch.tensor(matrix_np, device=device, dtype=torch.float32)
        
        if candidate_matrix.shape != reactant_matrix.shape:
            pass 

        diff_matrix = torch.abs(candidate_matrix - reactant_matrix)
        frozen_change = (diff_matrix * frozen_mask).sum().item()
        active_change = (diff_matrix * active_mask).sum().item()
        
        total_cost = (weights['frozen'] * frozen_change) - (weights['active'] * active_change)
        candidates_list.append((smi, count, matrix_np, total_cost))
        
    sorted_candidates = sorted(candidates_list, key=lambda x: x[3])
    return sorted_candidates

@torch.no_grad()
def inf(args, model, flow, data_loader, direction='exo'):
    model.eval()
    sample_size = args.sample_size
    final_results = defaultdict(dict) 

    for batch_idx, data_batch in enumerate(data_loader):
        data_batch.to(args.device)
        y_len = data_batch.src_lens
        
        x0 = data_batch.src_matrices
        src_smiles_list = data_batch.src_smiles_list 

        batch_size, n, n = x0.shape

        batch_size, n, n = x0.shape
        memory_budget = batch_size * n * n * args.sample_size

        if memory_budget <= 10 * 130 * 130 * 90:  # Conservative threshold: ~13GB
            split = 1
        elif memory_budget <= 20 * 130 * 130 * 90:  # Medium: needs one split
            split = 2
        else:  # Extra large molecules: split more times
            split = 3

        success = False
        while not success:
            try:
                traj_list = predict_pathway(args, batch_idx, data_batch, model, flow, split, dir=direction)
                success = True
            except Exception as e:
                if "out of memory" in str(e).lower() or isinstance(e, torch.cuda.OutOfMemoryError):
                    if split >= 32:
                        raise RuntimeError(f"OOM even with split={split}. Cannot proceed.") from e
                    split *= 2
                    print(f"⚠️ OOM during {direction}_prediction, retrying with split={split}")
                    torch.cuda.empty_cache()
                else:
                    raise

        last_step = traj_list[-1]
        product_BE_matrices = custom_round(last_step)
        product_BE_matrices_batch = torch.split(product_BE_matrices, sample_size)

        for idx in range(batch_size):
            reac_smi = src_smiles_list[idx]
            reac_mol = Chem.MolFromSmiles(reac_smi, ps) 
            
            product_matrices_sample = product_BE_matrices_batch[idx]
            matrices_unique, counts = torch.unique(product_matrices_sample, dim=0, return_counts=True)
            matrices_unique = matrices_unique.cpu().numpy()
            counts = counts.cpu().numpy()
            
            num_nodes = y_len[idx]

            for i in range(matrices_unique.shape[0]):
                pred_matrix_full = matrices_unique[i]
                count = int(counts[i])
                pred_matrix_sliced = pred_matrix_full[:num_nodes, :num_nodes]
                
                try:
                    pred_mol = BEmatrix_to_mol(reac_mol, pred_matrix_sliced)
                    if pred_mol:
                        pred_smi = standardize_smiles(pred_mol)
                        
                        temp_mol = Chem.MolFromSmiles(pred_smi, ps)
                        if temp_mol is None or any(a.GetAtomMapNum() == 0 for a in temp_mol.GetAtoms()):
                            continue
                            
                        pred_std = standardize_clean(pred_smi)
                        reac_std = standardize_clean(reac_smi)

                        if pred_std == reac_std or '[H+]' in pred_std or '[H-]' in pred_std or '[H][H]' in pred_std:
                            continue
                        elif not octet(pred_smi) or not check_biochemical_charge_sanity(pred_mol):
                            continue
                        elif pred_std in final_results[reac_smi]:
                            final_results[reac_smi][pred_smi][0] += count
                        else:
                            final_results[reac_smi][pred_smi] = [count, pred_matrix_sliced]
                            
                except Exception as e:
                    pass

    sorted_results = {}
    for reac_smi, products in final_results.items():
        sorted_results[reac_smi] = dict(sorted(products.items(), key=lambda item: item[1][0], reverse=True))
    return sorted_results
def Mechfind(args, model, flow, smiles_list, radical_remove=True, direction='exo'):
    test_dataset = ReactionDataset(args, smiles_list, reactant_only=True)
    try:
        test_loader = init_loader(args, test_dataset,
                                batch_size=args.test_batch_size,
                                shuffle=False, epoch=None, use_sort=False)
    except Exception as e:
        print(e)
        return
    
    results = inf(args, model, flow, test_loader, direction=direction)
    report = copy.deepcopy(results)
    
    if radical_remove:
        for reac_smi in report.keys():
            pred_list = list(report[reac_smi].keys())
            for smi in pred_list:
                if find_radical(smi):
                    del report[reac_smi][smi]
        
    return report
            
def step(args, model, flow, current_r_smi_list, p_smi, atom_type, chiral_atom, radical_remove=True):
    update = {}
    p_be = get_BE_matrix(p_smi)
    if args.filter_2d == True:
        frozen = 100.0
        active = 1.0
    else:
        frozen = 0
        active = 0
        
    p_be_tensor = torch.tensor(p_be, dtype=torch.float32, device=args.device)
    atom_type_tensor = torch.tensor(atom_type, device=args.device) 
    chiral_tensor = torch.tensor(chiral_atom, dtype=torch.float32, device=args.device)
    
    # 1. Batch inference
    print(f'Starting batch exo inference for {len(current_r_smi_list)} candidates')
    report_exo_batch = Mechfind(args, model, flow, current_r_smi_list, radical_remove=radical_remove, direction='exo')
    
    print(f'Starting batch endo inference for {len(current_r_smi_list)} candidates')
    report_endo_batch = Mechfind(args, model, flow, current_r_smi_list, radical_remove=radical_remove, direction='endo')
    
    # 2. Process results and apply 2D filters individually
    for idx, current_r_smi in enumerate(current_r_smi_list):
        try:
            aa_report = get_aa_list(current_r_smi)
            r_be = get_BE_matrix(current_r_smi)
        except Exception as e:
            print(f"Skip candidate because SMILES cannot be kekulized: {current_r_smi}. {e}")
            continue

        r_be_tensor = torch.tensor(r_be, dtype=torch.float32, device=args.device)
        aa_report_tensor = torch.tensor(aa_report, device=args.device)

        active_mask, frozen_mask, frozen_atom_mask = get_masks(r_be_tensor, p_be_tensor, atom_type_tensor, aa_report_tensor, chiral_tensor, k_hops=3)
        
        # Filter out amino acids, keeping only the Mask for Substrate atoms
        is_non_aa = (aa_report_tensor == 0)
        pure_frozen_substrate_mask = frozen_atom_mask & is_non_aa
        
        # Find the indices that are True (i.e. frozen and substrate atom indices)
        frozen_indices = torch.where(pure_frozen_substrate_mask)[0]
        
        # Convert to Map Number (since BE matrix index starts at 0, corresponding Map Number starts at 1)
        frozen_map_nums = [int(idx.item()) + 1 for idx in frozen_indices]
        
        # Process EXO
        report_exo = report_exo_batch.get(current_r_smi, {})
        ranked_exo = rank_mechfind_report(report_exo, r_be_tensor, p_be_tensor, active_mask, frozen_mask, weights={'frozen': frozen, 'active': active})
        
        for i in ranked_exo:
            smi = i[0]
            count = i[1]
            cand_be = i[2]
            score = i[3]
            smi_history = current_r_smi
            if args.filter_chem == True:
                try:
                    r_mol = Chem.MolFromSmiles(current_r_smi, ps)
                    p_mol = Chem.MolFromSmiles(smi, ps)
                    diff = np.abs(r_be - cand_be)
                    core_map_nums = [int(idx) + 1 for idx in np.where(diff.sum(axis=1) > 0)[0]]
                    chem_cost = evaluate_chemistry(r_mol, p_mol, current_r_smi, smi, core_map_nums, aa_report, frozen_map_nums)
                    score += chem_cost
                except Exception as e:
                    pass

            update[smi] = (i, count, score, 'exo', smi_history)

        # Process ENDO
        report_endo = report_endo_batch.get(current_r_smi, {})
        ranked_endo = rank_mechfind_report(report_endo, r_be_tensor, p_be_tensor, active_mask, frozen_mask, weights={'frozen': frozen, 'active': active})

        for i in ranked_endo:
            smi = i[0]
            count = i[1]
            cand_be = i[2]
            score = i[3]
            smi_history = current_r_smi
            
            if args.filter_chem == True:
                try:
                    r_mol = Chem.MolFromSmiles(current_r_smi, ps)
                    p_mol = Chem.MolFromSmiles(smi, ps)
                    diff = np.abs(r_be - cand_be)
                    core_map_nums = [int(idx) + 1 for idx in np.where(diff.sum(axis=1) > 0)[0]]
                    chem_cost = evaluate_chemistry(r_mol, p_mol, current_r_smi, smi, core_map_nums, aa_report, frozen_map_nums)
                    score += chem_cost
                except Exception as e:
                    pass

            update[smi] = (i, count, score, 'endo', smi_history)

    update = sorted(update.items(), key=lambda x: (x[1][2], x[1][1]), reverse=False)
    return update

# 🚀 Core Addition: Independent bidirectional splicing reconstruction function
def build_full_path(overlap_smi, r_std, p_std, fwd_label, bwd_label):
    mechanism = []
    energy_path = []
    score_path = []
    
    # 1. Trace back to Reactant (r_std)
    current_smi = overlap_smi
    while True:
        mechanism.append(current_smi)
        if current_smi == r_std:
            break
        energy = fwd_label[current_smi][0]
        next_smi = standardize_clean(fwd_label[current_smi][1])
        score = fwd_label[current_smi][2]
        
        energy_path.append(energy)
        score_path.append(score)
        current_smi = next_smi
        
    # Ensure the order starts from r_std
    mechanism = mechanism[::-1]
    energy_path = energy_path[::-1]
    score_path = score_path[::-1]
    
    # 2. Trace forward to Product (p_std)
    current_smi = overlap_smi
    while True:
        if current_smi == p_std:
            break
        energy = bwd_label[current_smi][0]
        # When tracing backward, the exo and endo perspectives need to be reversed
        energy = 'endo' if energy == 'exo' else 'exo'
        next_smi = standardize_clean(bwd_label[current_smi][1])
        score = bwd_label[current_smi][2]
        
        energy_path.append(energy)
        score_path.append(score)
        mechanism.append(next_smi)
        current_smi = next_smi
        
    return mechanism, energy_path, score_path

def main(args, top_k, num_rounds):
    set_seed(args.seed)
    result_dir = os.path.abspath(args.result_path)
    os.makedirs(result_dir, exist_ok=True)
    old_mechsolve_path = os.path.join(result_dir, "mechsolve_path.txt")
    old_state_smi = os.path.join(result_dir, "state_smi.txt")
    
    if os.path.exists(old_mechsolve_path):
        os.remove(old_mechsolve_path)
        log_rank_0(f"Deleted old {old_mechsolve_path}")
    
    if os.path.exists(old_state_smi):
        os.remove(old_state_smi)
        log_rank_0(f"Deleted old {old_state_smi}")
        
    args.device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    device = args.device
    if args.local_rank != -1:
        dist.init_process_group(backend=args.backend, init_method='env://', timeout=datetime.timedelta(0, 7200))
        torch.cuda.set_device(args.local_rank)
        torch.backends.cudnn.benchmark = True
    
    log_rank_0(f"Starting Mechsolve:")
    checkpoint = args.load_from
    state = torch.load(checkpoint, weights_only=False, map_location=device)
    pretrain_args = state["args"]
    pretrain_args.load_from = None
    pretrain_args.device = device
        
    pretrain_state_dict = state["state_dict"]
    pretrain_args.local_rank = args.local_rank

    attn_model, flow, state = init_model(pretrain_args)
    if hasattr(attn_model, "module"):
        attn_model = attn_model.module

    pretrain_state_dict = {k.replace("module.", ""): v for k, v in pretrain_state_dict.items()}
    attn_model.load_state_dict(pretrain_state_dict)
    log_rank_0(f"Loaded pretrained state_dict from {checkpoint}")

    attn_model.to(device)
    if flow is not None: flow.to(device)

    with open(args.reactions, 'r') as f:
        data = json.load(f)

    if not os.path.exists(args.mechanism_results):
        os.makedirs(os.path.dirname(args.mechanism_results), exist_ok=True)
        results = {}
        with open(args.mechanism_results, 'w') as f:
            json.dump(results, f, indent=4)
    else:
        try:
            with open(args.mechanism_results, 'r') as f:
                results = json.load(f)
        except (json.JSONDecodeError, FileNotFoundError):
            results = {}
    
    for mech_id, smi in data.items():
        mech_start_time = time.time()
        print(f'\n{"="*20} Start solving {mech_id} {"="*20}')

        fwd_label = defaultdict(tuple)
        bwd_label = defaultdict(tuple)

        preprocess_res = preprocess(smi)
        if preprocess_res is None or preprocess_res[0] is None:
            print("Preprocessing failed.")
            elapsed = time.time() - mech_start_time
            results[mech_id] = {'Mechanism': 'Preprocessing failed', 'Path': 'Preprocessing failed', 'time_s': round(elapsed, 2)}
            continue
        
        map_result, atom_type, chiral_atom = preprocess_res
        r_smi, p_smi = map_result.split('>>')
        p_std = standardize_clean(p_smi)
        r_std = standardize_clean(r_smi)
        current_r_smi_list = [r_smi]
        current_p_smi_list = [p_smi]

        r_pool = set([r_std])
        p_pool = set([p_std])
        
        # 🚀 Core Addition: Store all successful mechanisms reaching the end
        completed_mechanisms = []

        for iteration in range(num_rounds):
            print(f'\nStart iteration {iteration}')
            
            if not current_r_smi_list and not current_p_smi_list:
                print("No more active candidates in beam. Ending search early.")
                break

            # ================= Forward Inference =================
            if current_r_smi_list:
                print('Start forward inferencing')
                fwd_results_filtered = []
                fwd_set = set()
                
                for times in range(5):
                    fwd_results = step(args, attn_model, flow, current_r_smi_list, p_smi, atom_type, chiral_atom, radical_remove=True)
                    score_count = 0
                    for i in range(len(fwd_results)):
                        smi = fwd_results[i][0]
                        score = fwd_results[i][1][2]
                        if score < 10:
                            score_count += 1
                        elif score == float('inf'):
                            continue

                        mech_type = fwd_results[i][1][3]
                        history = fwd_results[i][1][4]
                        smi_std = standardize_clean(smi)
                        
                        if iteration == 0 and (smi_std == p_std or smi_std in p_pool):
                            continue
                        
                        if smi_std in fwd_set or smi_std in r_pool:
                            continue
                        
                        # 🚀 Product Pool met, this branch has reached the destination!
                        if smi_std in p_pool or smi_std == p_std:
                            if fwd_label[smi_std] == ():
                                fwd_label[smi_std] = (mech_type, history, f"{round(score, 2)} (FWD)")
                            
                            mech, e_path, s_path = build_full_path(smi_std, r_std, p_std, fwd_label, bwd_label)
                            
                            # Check that we do not store duplicate mechanisms
                            if not any(m['Mechanism'] == mech for m in completed_mechanisms):
                                numeric_scores = [float(s.split()[0]) for s in s_path]
                                total_score = round(sum(numeric_scores), 2)
                                avg_score = round(total_score / len(numeric_scores), 2) if len(numeric_scores) > 0 else 0.0
                                
                                completed_mechanisms.append({
                                    'Mechanism': mech, 
                                    'Path': e_path, 
                                    'Scores': s_path,
                                    'Total_Score': total_score,
                                    'Avg_Score': avg_score
                                })
                                print(f"🔥 Linked during FWD! Path length: {len(mech)}, Total Score: {total_score}, Avg Score: {avg_score}")
                            
                            # Key pruning: use continue to remove this successful branch completely from future Beam candidates!
                            continue 
                            
                        fwd_set.add(smi_std)
                        fwd_results_filtered.append(fwd_results[i])
                        if fwd_label[smi_std] == ():
                            fwd_label[smi_std] = (mech_type, history, f"{round(score, 2)} (FWD)")
                            r_pool.add(smi_std)

                    if score_count > 5:
                        break
                        
                fwd_results_filtered = sorted(fwd_results_filtered, key=lambda x: (x[1][2], x[1][1]), reverse=False)
                
                scored_candidates = []
                indiv_score = []
                rank = 0
                
                for idx, cand in enumerate(fwd_results_filtered):
                    cand_smi = cand[0]
                    score = cand[1][2]
                        
                    rank += 1
                    scored_candidates.append(cand_smi)
                    indiv_score.append(score)
                    if rank >= top_k:
                        break

                if scored_candidates:
                    current_r_smi_list = scored_candidates
                    list_report = [standardize_clean(smi) for smi in current_r_smi_list]
                    print(f'current_r_smi_list: {list_report}')
                    print(f'current_r_std_smi_list updated. Current score: {indiv_score}\n')
                else:
                    print(f"      [Warning] No valid candidates after forward screening. Keeping current SMILES.")

            # ================= Backward Inference =================
            if args.bidirectional and current_p_smi_list:
                print('Start backward inferencing')
                bwd_set = set()
                bwd_results_filtered = []
                score_count = 0
                
                for times in range(5):
                    bwd_results = step(args, attn_model, flow, current_p_smi_list, r_smi, atom_type, chiral_atom, radical_remove=True)
                    for i in range(len(bwd_results)):
                        smi = bwd_results[i][0]
                        score = bwd_results[i][1][2]
                        if score < 10:
                            score_count += 1
                        elif score == float('inf'):
                            continue

                        mech_type = bwd_results[i][1][3]
                        history = bwd_results[i][1][4]
                        smi_std = standardize_clean(smi)

                        if iteration == 0 and (smi_std == r_std or smi_std in r_pool):
                            continue

                        if smi_std in bwd_set or smi_std in p_pool:
                            continue

                        # 🚀 Reactant Pool met, this reverse branch has reached the destination!
                        if smi_std in r_pool or smi_std == r_std:   
                            if bwd_label[smi_std] == ():
                                bwd_label[smi_std] = (mech_type, history, f"{round(score, 2)} (BWD)")
                            
                            mech, e_path, s_path = build_full_path(smi_std, r_std, p_std, fwd_label, bwd_label)
                            
                            if not any(m['Mechanism'] == mech for m in completed_mechanisms):
                                numeric_scores = [float(s.split()[0]) for s in s_path]
                                total_score = round(sum(numeric_scores), 2)
                                avg_score = round(total_score / len(numeric_scores), 2) if len(numeric_scores) > 0 else 0.0
                                
                                completed_mechanisms.append({
                                    'Mechanism': mech, 
                                    'Path': e_path, 
                                    'Scores': s_path,
                                    'Total_Score': total_score,
                                    'Avg_Score': avg_score
                                })
                                print(f"🔥 Linked during BWD! Path length: {len(mech)}, Total Score: {total_score}, Avg Score: {avg_score}")
                            
                            # Key pruning: kick out! Do not add to the next Beam round
                            continue 

                        bwd_set.add(smi_std)
                        bwd_results_filtered.append(bwd_results[i])
                        if bwd_label[smi_std] == ():
                            bwd_label[smi_std] = (mech_type, history, f"{round(score, 2)} (BWD)")
                            p_pool.add(smi_std)

                    if score_count > 5:
                        break

                bwd_results_filtered = sorted(bwd_results_filtered, key=lambda x: (x[1][2], x[1][1]), reverse=False)
                
                scored_candidates = []
                indiv_score = []
                rank = 0
                for idx, cand in enumerate(bwd_results_filtered):
                    cand_smi = cand[0]
                    score = cand[1][2]
                        
                    rank += 1
                    scored_candidates.append(cand_smi)
                    indiv_score.append(score)
                    if rank >= top_k:
                        break

                if scored_candidates:
                    current_p_smi_list = scored_candidates
                    list_report = [standardize_clean(smi) for smi in current_p_smi_list]
                    print(f'current_p_smi_list: {list_report}')
                    print(f'current_p_std_smi_list updated. Current score: {indiv_score}\n')
                else:
                    print(f"      [Warning] No valid candidates after backward screening. Keeping current SMILES.")

        # ================= Summary processing after Exhaustive Search ends =================
        elapsed = time.time() - mech_start_time
        
        if len(completed_mechanisms) > 0:
            # Sort by mechanism length (fewest steps), and by average score (ascending) if lengths are equal
            completed_mechanisms_sorted = sorted(completed_mechanisms, key=lambda x: (len(x['Mechanism']), x['Avg_Score']))
            
            print(f'\n✅ {mech_id} solved in {elapsed:.1f}s. Exhaustive Search found {len(completed_mechanisms_sorted)} possible mechanisms!')
            
            for idx, m in enumerate(completed_mechanisms_sorted):
                m['time_s'] = round(elapsed, 2)  # Store the elapsed calculation time in each candidate mechanism
                print(f"  [{idx+1}] Path length: {len(m['Mechanism'])}, Total Score: {m.get('Total_Score')}, Avg: {m.get('Avg_Score')}")
                
            results[mech_id] = completed_mechanisms_sorted
        else:
            print(f'\n⏱️ {mech_id} not solved, elapsed {elapsed:.1f}s')
            results[mech_id] = [{'Mechanism': None, 'Path': None, 'Scores': None, 'Total_Score': None, 'Avg_Score': None, 'time_s': round(elapsed, 2)}]

        # Write the progress immediately after solving each enzyme to prevent data loss upon interruption
        with open(args.mechanism_results, 'w') as f:
            json.dump(results, f, indent=4)
                    

if __name__ == "__main__":
    args = Args()
    args.local_rank = int(os.environ["LOCAL_RANK"]) if os.environ.get("LOCAL_RANK") else -1
    logger = setup_logger(args, "ezsolver")
    log_args(args, 'evaluation') 
    main(args, top_k=args.beam_size, num_rounds=args.max_depth)