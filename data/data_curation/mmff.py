import os
import json
from rdkit import Chem
from rdkit.Chem import AllChem

def get_mmff94_energy(smiles, num_confs=10):
    components = smiles.split('.')
    total_energy = 0.0
    for comp in components:
        mol = Chem.MolFromSmiles(comp)
        if mol is None:
            return float('inf')
        
        mol = Chem.AddHs(mol)
        for atom in mol.GetAtoms():
            atom.SetAtomMapNum(0)

        if not AllChem.MMFFHasAllMoleculeParams(mol):
            return float('inf')

        conf_ids = AllChem.EmbedMultipleConfs(mol, numConfs=num_confs, randomSeed=42)
        
        if not conf_ids:
            return float('inf')
        
        energies = []
        for conf_id in conf_ids:
            props = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94")
            ff = AllChem.MMFFGetMoleculeForceField(mol, props, confId=conf_id)
            
            # Minimize energy
            ff.Minimize()
            energy = ff.CalcEnergy()
            energies.append(energy)

        if not energies:
            return float('inf')
        total_energy += min(energies)

    return total_energy

def reaction_direction(smi):
    reactant_smi, product_smi = smi.split(">>")
    energy_r = get_mmff94_energy(reactant_smi)
    energy_p = get_mmff94_energy(product_smi)
    
    delta_e = energy_p - energy_r
    
    if delta_e < 0: 
        return 'Forward'
    else:
        return "Backward"

def main():
    # Read and write files relative to the directory of this script
    script_dir = os.path.dirname(os.path.abspath(__file__))
    input_dir = os.path.join(script_dir, 'mapped_reactions')
    
    if not os.path.exists(input_dir):
        print(f"❌ Input directory not found: {input_dir}")
        return

    # Find all JSON files in mapped_reactions
    json_files = [f for f in os.listdir(input_dir) if f.endswith('.json')]
    if not json_files:
        print(f"No JSON files found in {input_dir}")
        return

    for json_file in json_files:
        category = os.path.splitext(json_file)[0]
        input_path = os.path.join(input_dir, json_file)
        
        output_fwd_path = os.path.join(input_dir, f"{category}_fwd.txt")
        output_bwd_path = os.path.join(input_dir, f"{category}_bwd.txt")
        output_combined_path = os.path.join(input_dir, f"{category}_combined.txt")

        print(f"\nProcessing JSON file: {input_path}")
        with open(input_path, 'r', encoding='utf-8') as f:
            reactions = json.load(f)

        fwd = []
        bwd = []
        failed = []

        for k, smi in reactions.items():
            # smi is reactant>>product
            try:
                # Replace '*' with 'C' for molecular force field calculations
                new_smi = smi.replace('*', 'C')
                direction = reaction_direction(new_smi)
                
                if direction == 'Forward':
                    fwd.append(smi)
                else:
                    bwd.append(smi)
            except Exception as e:
                print(f"❌ Reaction {k} could not be processed: {e}")
                failed.append(smi)

        print(f"Statistical results for {category}:")
        print(f" - Forward count: {len(fwd)}")
        print(f" - Backward count: {len(bwd)}")
        print(f" - Failed count: {len(failed)}")

        # Write forward and backward files (retaining trailing '|' format)
        if fwd:
            print(f"Writing forward reactions to: {output_fwd_path}")
            fwd_txt = "|\n".join(fwd) + '|\n'
            with open(output_fwd_path, "w", encoding='utf-8') as f:
                f.write(fwd_txt)

        if bwd:
            print(f"Writing backward reactions to: {output_bwd_path}")
            bwd_txt = "|\n".join(bwd) + '|\n'
            with open(output_bwd_path, "w", encoding='utf-8') as f:
                f.write(bwd_txt)

        # Write combined file (backward reactions need to be flipped to forward)
        combine = []
        for smi in fwd:
            reactant, product = smi.split(">>")
            combine.append(f"{reactant}>>{product}|")

        for smi in bwd:
            reactant, product = smi.split(">>")
            combine.append(f"{product}>>{reactant}|")

        if combine:
            print(f"Writing combined reactions to: {output_combined_path}")
            combine_txt = "\n".join(combine) + '\n'
            with open(output_combined_path, "w", encoding='utf-8') as f:
                f.write(combine_txt)

    print("\n🎉 All files processed successfully!")

if __name__ == '__main__':
    main()
