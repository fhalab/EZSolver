from collections import Counter
from rdkit import Chem
from rxnmapper import RXNMapper
from collections import defaultdict

  
def common_items(list_a, list_b):
    
    count_a = Counter(list_a)
    count_b = Counter(list_b)

    common_counts = count_a & count_b
    
    remain_a_counts = count_a - count_b
    remain_b_counts = count_b - count_a

    remain_a = list(remain_a_counts.elements())
    remain_b = list(remain_b_counts.elements())
    removed_items = list(common_counts.elements())

    return remain_a, remain_b, removed_items
    
def extract_molecule(smi):
    parts = smi.split(">>")
    reactant = parts[0]
    product = parts[1]
    reactants = reactant.split('.')
    products = product.split('.')
    r, p, secondary = common_items(reactants, products)
    return r, p, secondary


def generate_atom_mapping(r, p):

    rxn_mapper = RXNMapper()
    reaction_smiles = f"{'.'.join(r)}>>{'.'.join(p)}"
    
    try:
        results = rxn_mapper.get_attention_guided_atom_maps([reaction_smiles])
        mapped_rxn = results[0]['mapped_rxn']
        mapped_reactant, mapped_product = mapped_rxn.split('>>')
        return mapped_reactant, mapped_product
        
    except Exception as e:
        print(f"❌ Mapping failed: {e}")
        return None, None
  
def check_mapping_consistency(reactant_smi: str, product_smi: str):
    mol_r = Chem.MolFromSmiles(reactant_smi)
    mol_p = Chem.MolFromSmiles(product_smi)
    
    if not mol_r or not mol_p:
        return False

    def get_map_info(mol, name):
        mapping = {}
        no_map_count = 0
        for atom in mol.GetAtoms():
            map_id = atom.GetAtomMapNum()
            if map_id == 0:
                no_map_count += 1
            else:
                mapping[map_id] = atom.GetSymbol()
            
        return mapping

    r_map = get_map_info(mol_r, "Reactant")
    p_map = get_map_info(mol_p, "Product")

    is_valid = True
    
    r_ids = set(r_map.keys())
    p_ids = set(p_map.keys())
    
    missing_in_p = r_ids - p_ids
    if missing_in_p:
        is_valid = False

    missing_in_r = p_ids - r_ids
    if missing_in_r:
        is_valid = False

    common_ids = r_ids.intersection(p_ids)
    for mid in common_ids:
        if r_map[mid] != p_map[mid]:
            print(f"❌ Consistency Error: Map ID {mid} is {r_map[mid]} in Reactant but {p_map[mid]} in Product")
            is_valid = False

    if is_valid:
        return True
    else:
        return False

def fill_in_common(common, current_max_num):
    
    new_smiles_list = []
    
    
    counter = current_max_num

    for smi in common:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue

  
        mol = Chem.AddHs(mol)


        Chem.Kekulize(mol, clearAromaticFlags=True)

 
        for atom in mol.GetAtoms():
            counter += 1
            atom.SetAtomMapNum(counter)

        new_smi = Chem.MolToSmiles(mol, kekuleSmiles=True, allHsExplicit=True)
        new_smiles_list.append(new_smi)

    return new_smiles_list


def map_H(reactant, product):
    """
    Input: rxnmapper-mapped reaction SMILES (implicit H)
    Output: number of protorn transfer, reaction SMILES with explicit H and mapped protons
    """
    reactants = [Chem.AddHs(Chem.MolFromSmiles(smi)) for smi in reactant.split('.')]
    products = [Chem.AddHs(Chem.MolFromSmiles(smi)) for smi in product.split('.')]

    # --- Index heavy atoms by atom map ---
    def index_atoms(mols):
        idx = defaultdict(list)
        for mol in mols:
            for atom in mol.GetAtoms():
                if atom.GetAtomicNum() != 1:  # heavy atom
                    amap = atom.GetAtomMapNum()
                    idx[amap].append(atom)
        return idx
    
    
    r_atoms = index_atoms(reactants)
    p_atoms = index_atoms(products)
    current_max_num = max(r_atoms.keys()) 

    # --- Collect hydrogens per heavy atom ---
    def get_attached_H(atom):
        return [
            nbr for nbr in atom.GetNeighbors()
            if nbr.GetAtomicNum() == 1
        ]

    lost_H = []
    gained_H = []

    for amap in r_atoms:
        if amap not in p_atoms:
            continue

        r_atom = r_atoms[amap][0]
        p_atom = p_atoms[amap][0]

        r_H = get_attached_H(r_atom)
        p_H = get_attached_H(p_atom)

        delta = len(p_H) - len(r_H)

        if delta < 0:
            lost_H.extend(r_H[:abs(delta)])
            r_H = r_H[abs(delta):]
        elif delta > 0:
            gained_H.extend(p_H[:delta])
            p_H = p_H[delta:]

        assert len(p_H) == len(r_H)
        
        for h_r, h_p in zip(r_H, p_H):
            h_map = current_max_num + 1
            current_max_num = h_map
            h_r.SetAtomMapNum(h_map)
            h_p.SetAtomMapNum(h_map)


    print(f'Unpaired H: {len(lost_H)}')
    pt = len(lost_H)
    
    for h_r, h_p in zip(lost_H, gained_H):
        current_max_num += 1
        h_r.SetAtomMapNum(current_max_num)
        h_p.SetAtomMapNum(current_max_num)
        

    # --- Clear unmapped H (optional safety) ---
    for mol in reactants + products:
        for atom in mol.GetAtoms():
            if atom.GetAtomicNum() == 1 and atom.GetAtomMapNum() == 0:
                print("Warning: unmapped atoms")
                return None, None, None, None

    # --- Rebuild reaction ---
    new_reactants = '.'.join([Chem.MolToSmiles(mol, allHsExplicit=True, kekuleSmiles=True) for mol in reactants])
    new_products = '.'.join([Chem.MolToSmiles(mol, allHsExplicit=True, kekuleSmiles=True) for mol in products])
    # new_rxn = f'{new_reactants}>>{new_products}'

    return pt, new_reactants, new_products, current_max_num