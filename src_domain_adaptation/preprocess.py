import os
from sklearn.model_selection import train_test_split
from rdkit import Chem

file_path = '/resources/hmdb_smiles.tsv'
print(f"Loading data from {file_path}...")

valid_smiles = []
with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
    for line in f:
        parts = line.strip().split()
        if len(parts) > 0:
            smiles = parts[-1].strip()
            
            # 1. Drop massive molecules
            if len(smiles) <= 120:
                try:
                    # 2. Strict RDKit Validation
                    if Chem.MolFromSmiles(smiles) is not None:
                        valid_smiles.append(smiles)
                except:
                    pass

print(f"Purged invalid/oversized molecules. Remaining safe molecules: {len(valid_smiles)}")

# Split
train_smiles, val_smiles = train_test_split(valid_smiles, test_size=0.2, random_state=42)

# Create folders inside the BioNeMo workspace
os.makedirs('/workspace/bionemo_data/dataset/train', exist_ok=True)
os.makedirs('/workspace/bionemo_data/dataset/val', exist_ok=True)
os.makedirs('/workspace/bionemo_data/dataset/test', exist_ok=True)

# Write purely raw text files (NO HEADERS, NO QUOTING, NO TRAILING NEWLINES)
with open('/workspace/bionemo_data/dataset/train/data.csv', 'w') as f:
    f.write('\n'.join(train_smiles))
with open('/workspace/bionemo_data/dataset/val/data.csv', 'w') as f:
    f.write('\n'.join(val_smiles))
with open('/workspace/bionemo_data/dataset/test/data.csv', 'w') as f:
    f.write('\n'.join(val_smiles))

print("Preprocess complete.")