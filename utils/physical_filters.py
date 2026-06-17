from rdkit import Chem
from rdkit.Chem import Descriptors
import numpy as np

ps = Chem.SmilesParserParams()
ps.removeHs = False
ps.sanitize = True

def evaluate_chemistry(r_mol, p_mol, r_smi, p_smi, core_map_nums, aa_map, frozen_map_nums):
    cost = 0.0
    
    # 🌟 Internal helper function: check if carbon atom is in Oxocarbenium state
    def is_oxocarbenium(c_atom):
        # Form 1: Carbon is positively charged and connected to Oxygen ([C+]-O)
        if c_atom.GetFormalCharge() == 1:
            for neighbor in c_atom.GetNeighbors():
                if neighbor.GetSymbol() == 'O':
                    return True
        # Form 2: Carbon is double bonded to a positively charged Oxygen (C=[O+])
        for bond in c_atom.GetBonds():
            if bond.GetBondType() == Chem.BondType.DOUBLE:
                neighbor = bond.GetOtherAtom(c_atom)
                if neighbor.GetSymbol() == 'O' and neighbor.GetFormalCharge() == 1:
                    return True
        return False

    # 🌟 Establish ID mapping tables for Reactant and Product {MapNum: Atom Object}
    r_map_dict = {atom.GetAtomMapNum(): atom for atom in r_mol.GetAtoms() if atom.GetAtomMapNum() > 0}
    p_map_dict = {atom.GetAtomMapNum(): atom for atom in p_mol.GetAtoms() if atom.GetAtomMapNum() > 0}
    
    # The loop runs on the actual Map Number (ID number)
    for map_num in core_map_nums:
        # Safety check: ensure this ID exists in both reactant and product
        if map_num not in r_map_dict or map_num not in p_map_dict:
            continue
            
        r_atom = r_map_dict[map_num]
        p_atom = p_map_dict[map_num]
        atom_symbol = r_atom.GetSymbol()
        
        # ==========================================
        # 🔵 Amino Acid Defense (Enzymatic Amino Acid exclusive)
        # ==========================================
        # Look up aa_map using map_num - 1 to check if this atom is an enzymatic amino acid
        is_aa = (map_num - 1) < len(aa_map) and aa_map[map_num - 1] > 0
        
        if is_aa:
            # ⚔️ Defense Line A: Block Asp/Glu orthoacid hallucination, protect all amino acid carbon skeletons
            if atom_symbol == 'C':
                r_neighbor_maps = set([n.GetAtomMapNum() for n in r_atom.GetNeighbors() if n.GetSymbol() != 'H' and n.GetAtomMapNum() > 0])
                p_neighbor_maps = set([n.GetAtomMapNum() for n in p_atom.GetNeighbors() if n.GetSymbol() != 'H' and n.GetAtomMapNum() > 0])
                
                # Neighbor combination and hybridization of enzymatic carbon atoms are absolutely not allowed to change!
                if r_neighbor_maps != p_neighbor_maps or r_atom.GetHybridization() != p_atom.GetHybridization():
                    return float('inf')  # Capital punishment: prohibit orthoacid generation or destroying any sidechain aliphatic carbons

            # ⚔️ Defense Line B: Block Arg, Asn, Gln inactive nitrogen atoms from nucleophilic attack
            elif atom_symbol == 'N':
                # If this is a non-aromatic nitrogen atom (exclude His)
                if not r_atom.GetIsAromatic():
                    # Check if it is bonded to an sp2 carbon (Guanidinium or Amide)
                    bonded_to_sp2_c = any(
                        n.GetSymbol() == 'C' and n.GetHybridization() == Chem.HybridizationType.SP2
                        for n in r_atom.GetNeighbors()
                    )
                    
                    # If resonance stabilized, it is absolutely impossible for it to act as a nucleophile to bond with more heavy atoms!
                    if bonded_to_sp2_c:
                        r_deg = sum([1 for n in r_atom.GetNeighbors() if n.GetSymbol() != 'H'])
                        p_deg = sum([1 for n in p_atom.GetNeighbors() if n.GetSymbol() != 'H'])
                        if p_deg != r_deg:
                            return float('inf')  # Capital punishment: prohibit resonance nitrogen atoms from changing heavy atom bonding

        # 1. Aromaticity absolute protection (double insurance)
        r_is_aromatic = r_atom.GetIsAromatic()
        p_is_aromatic = p_atom.GetIsAromatic()
        
        if r_is_aromatic:
            if not p_is_aromatic:
                return float('inf') 
            
            r_hyb = r_atom.GetHybridization()
            p_hyb = p_atom.GetHybridization()
            if r_hyb != Chem.HybridizationType.SP3 and p_hyb == Chem.HybridizationType.SP3:
                 return float('inf') 

        # 2. Block SP hybridization (Ketene/Alkyne) hallucination
        r_hyb = r_atom.GetHybridization()
        p_hyb = p_atom.GetHybridization()
        if r_hyb == Chem.HybridizationType.SP2 and p_hyb == Chem.HybridizationType.SP:
             return float('inf')

        # ==========================================
        # 🟢 Carbon Chemistry Rules
        # ==========================================
        if atom_symbol == 'C':
            
            # --- 🏆 Activated Intermediate Reward: Oxocarbenium (Oxonium Ion) ---
            # If the reactant is not oxocarbenium but the product forms oxocarbenium ion, give high reward
            if not is_oxocarbenium(r_atom) and is_oxocarbenium(p_atom):
                cost -= 200.0  # 💡 Value can be fine-tuned based on your other weights (e.g. 50 ~ 150)
                
            r_hyb = r_atom.GetHybridization()
            p_hyb = p_atom.GetHybridization()

            # --- 🛡️ Absolute Defense 2: Minimalist SP hybridization blocking ---
            # Directly block unreasonable sp2 -> sp conversion (such as generating Ketene or Allene)
            if r_hyb == Chem.HybridizationType.SP2 and p_hyb == Chem.HybridizationType.SP:
                return float('inf') # ⚔️ Capital punishment

            # --- Rules 1 & 2: Oxidation State (OS) analysis ---
            r_os = sum([bond.GetBondTypeAsDouble() for bond in r_atom.GetBonds() if bond.GetOtherAtom(r_atom).GetSymbol() in ['O', 'N', 'S', 'P', 'F', 'Cl', 'Br', 'I']])
            p_os = sum([bond.GetBondTypeAsDouble() for bond in p_atom.GetBonds() if bond.GetOtherAtom(p_atom).GetSymbol() in ['O', 'N', 'S', 'P', 'F', 'Cl', 'Br', 'I']])
            
            is_p_sp3 = (p_hyb == Chem.HybridizationType.SP3) or (p_atom.GetDegree() == 4)
            is_r_sp3 = (r_hyb == Chem.HybridizationType.SP3) or (r_atom.GetDegree() == 4)
            is_p_sp2 = (p_hyb == Chem.HybridizationType.SP2) or (p_atom.GetDegree() == 3 and not is_p_sp3)
            is_r_sp2 = (r_hyb == Chem.HybridizationType.SP2) or (r_atom.GetDegree() == 3 and not is_r_sp3)

            if is_r_sp2 and is_p_sp3:
                cost -= 50.0  
            elif is_r_sp3 and is_p_sp2:
                cost -= 50.0  

            if r_hyb == p_hyb == Chem.HybridizationType.SP2:
                if r_os > 1 and p_os>1:
                    r_neighbor_map_number = [n.GetAtomMapNum() for n in r_atom.GetNeighbors() if n.GetAtomMapNum() > 0]
                    p_neighbor_map_number = [n.GetAtomMapNum() for n in p_atom.GetNeighbors() if n.GetAtomMapNum() > 0]
                    
                    if set(r_neighbor_map_number) != set(p_neighbor_map_number):
                        return float('inf')

            heteroatoms = ['O', 'N', 'S', 'P', 'F', 'Cl', 'Br', 'I']
            r_het_maps = set([n.GetAtomMapNum() for n in r_atom.GetNeighbors() if n.GetSymbol() in heteroatoms and n.GetAtomMapNum() > 0])
            p_het_maps = set([n.GetAtomMapNum() for n in p_atom.GetNeighbors() if n.GetSymbol() in heteroatoms and n.GetAtomMapNum() > 0])
            
            # If heteroatom exchange occurs (heteroatom leaves or new heteroatom attaches)
            if r_het_maps != p_het_maps: 
                # Restrict this rule to sp3 -> sp3 direct substitution (SN1/SN2 like) only
                if is_r_sp3 and is_p_sp3:
                    if r_os >= 2:
                        cost -= 100.0  # Reward: legitimate substitution on anomeric carbon/acetal/hemiacetal
                    elif r_os < 2:
                        cost += 100.0

        # ==========================================
        # 🟣 Phosphorus Chemistry Rules
        # ==========================================
        elif atom_symbol == 'P':
            r_degree = sum([1 for n in r_atom.GetNeighbors() if n.GetSymbol() != 'H'])
            p_degree = sum([1 for n in p_atom.GetNeighbors() if n.GetSymbol() != 'H'])
            r_oxygens = [n for n in r_atom.GetNeighbors() if n.GetSymbol() == 'O']
            
            if len(r_oxygens) >= 3:
                if r_degree == 4 and p_degree == 5:
                    cost -= 50.0  
                elif r_degree == 5 and p_degree == 4:
                    cost -= 50.0  
                elif r_degree == 4 and p_degree == 4:
                    r_neighbor_maps = set([n.GetAtomMapNum() for n in r_atom.GetNeighbors() if n.GetSymbol() != 'H'])
                    p_neighbor_maps = set([n.GetAtomMapNum() for n in p_atom.GetNeighbors() if n.GetSymbol() != 'H'])
                    if r_neighbor_maps != p_neighbor_maps:
                        return float('inf')  

    # ==========================================
    # 🔴 General Rules (SSSR Precise Ring Defense)
    # ==========================================
    r_ring_info = r_mol.GetRingInfo()
    p_ring_info = p_mol.GetRingInfo()
    
    # 🛡️ Absolute Defense & Hierarchical Penalties: Prohibit unreasonable ring stitching
    for p_ring in p_ring_info.AtomRings():
        ring_len = len(p_ring)
        
        # Inspect rings of size <= 4 (high strain small rings) or >= 8 (entropy penalized large rings)
        if ring_len in [3, 4] or ring_len >= 8:
            
            # Calculate how many bonds in the ring perimeter are "newly formed"
            new_bonds_count = 0
            for i in range(ring_len):
                idx1 = p_ring[i]
                idx2 = p_ring[(i+1) % ring_len]
                
                map1 = p_mol.GetAtomWithIdx(idx1).GetAtomMapNum()
                map2 = p_mol.GetAtomWithIdx(idx2).GetAtomMapNum()
                
                if map1 in r_map_dict and map2 in r_map_dict:
                    r_idx1 = r_map_dict[map1].GetIdx()
                    r_idx2 = r_map_dict[map2].GetIdx()
                    if r_mol.GetBondBetweenAtoms(r_idx1, r_idx2) is None:
                        new_bonds_count += 1  
                else:
                    new_bonds_count += 1 
                    
            # 💡 If this ring is "stitched" (contains new bonds)
            if new_bonds_count > 0:
                
                # ⚔️ Defense A: Terminal stitching of rings larger than 7 members (>= 8)
                if ring_len >= 8:
                    return float('inf')  # Capital punishment: not allowed by entropy effect
                    
                # ⚔️ Defense B: New stitching of 3 or 4-membered rings
                if ring_len in [3, 4]:
                    has_extreme_strain = False
                    for idx in p_ring:
                        atom = p_mol.GetAtomWithIdx(idx)
                        hyb = atom.GetHybridization()
                        if hyb in [Chem.HybridizationType.SP2, Chem.HybridizationType.SP]:
                            has_extreme_strain = True
                            break
                            
                    if has_extreme_strain:
                        return float('inf') # Capital punishment: contains SP2/SP, angle strain is off the charts, absolutely impossible
                    else:
                        # 🎯 Added: Although all-SP3 small rings are not immediately sentenced to death, they are heavily penalized
                        cost += 1000.0  # Impose heavy penalty to force the model to find strain-free open-chain alternatives

    return cost

def find_radical(smi):
    mol = Chem.MolFromSmiles(smi)
    try:
        num_radicals = Descriptors.NumRadicalElectrons(mol)
    except:
        return True
    if num_radicals > 0:
        return True
    else:
        return False
        

def octet(smi):
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return False
        
    pt = Chem.GetPeriodicTable()
    incomplete_atoms = []
    
    main_group_elements = {5, 6, 7, 8, 9, 15, 16, 17, 35, 53} # B, C, N, O, F, P, S, Cl, Br, I

    for atom in mol.GetAtoms():
        atomic_num = atom.GetAtomicNum()
        
        if atomic_num == 1 or atomic_num not in main_group_elements:
            continue

        outer_elecs = pt.GetNOuterElecs(atomic_num)

        formal_charge = atom.GetFormalCharge()

        total_valence = atom.GetTotalValence()

        octet_electrons = outer_elecs - formal_charge + total_valence

        if octet_electrons < 8:
            incomplete_atoms.append(octet_electrons)
            
    has_violation = len(incomplete_atoms) == 0
    return has_violation


def check_biochemical_charge_sanity(mol):
    # Whitelist of metal ions allowed to have multiple charges (e.g. Mg2+, Zn2+, Fe2+/3+, Ca2+, Mn2+, Cu+/2+)
    allowed_metals = {12, 20, 25, 26, 29, 30}
    
    for atom in mol.GetAtoms():
        charge = atom.GetFormalCharge()
        atomic_num = atom.GetAtomicNum()
        degree = atom.GetDegree() # Total bonds connected to heavy atoms and explicit hydrogen (excluding bond order)
        
        # 🚨 Rule 1: Reject extreme local charge (single heavy atom carrying charge of ±2 or more)
        if abs(charge) >= 2 and atomic_num not in allowed_metals:
            return False
            
        # 🚨 Rule 2: Carbanion (C-) review
        if atomic_num == 6 and charge == -1:
            has_resonance = False
            for neighbor in atom.GetNeighbors():
                if neighbor.GetIsAromatic():
                    has_resonance = True
                    break
                
                for bond in neighbor.GetBonds():
                    if bond.GetBondTypeAsDouble() > 1.0: # Find double or triple bonds
                        has_resonance = True
                        break
                        
                if has_resonance:
                    break
                
                if neighbor.GetAtomicNum() in (15, 16):
                    has_resonance = True
                    break
                    
            if not has_resonance:
                return False

        # 🚨 Rule 3: Unreasonable charge and bonding combination of Oxygen atoms
        if atomic_num == 8:
            total_valence = atom.GetTotalValence()
            
            if charge == -1 and total_valence > 1:
                return False
                
            # Oxocarbenium (C=O+-C), Acylium (C≡O+), and Oxonium (R3O+)
            if charge == 1 and total_valence != 3: 
                return False

        # 🚨 Rule 4: Abnormal status of Nitrogen atoms
        if atomic_num == 7:
            # Nitrogen anions (N-) usually only appear in deprotonated amides or aromatic heterocycles, and can only connect to 2 atoms.
            if charge == -1 and degree > 2:
                return False

    return True