import os

# 0. DEEP DIAGNOSTICS: Force CUDA to report exact crash locations
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

import pandas as pd
import numpy as np
import torch
import torch.distributed as dist
import pytorch_lightning as pl
from bionemo.model.molecule.molmim.molmim_model import MolMIMModel
from torch.nn.utils.rnn import pad_sequence

print("Launching domain adapted MolMIM inside Container...")

# 1. Megatron configuration
os.environ["MASTER_ADDR"] = "localhost"
os.environ["MASTER_PORT"] = "12345"
os.environ["WORLD_SIZE"] = "1"
os.environ["RANK"] = "0"
os.environ["LOCAL_RANK"] = "0"

if not dist.is_initialized():
    print("Initializing dummy distributed process group...")
    dist.init_process_group(backend="nccl" if torch.cuda.is_available() else "gloo", rank=0, world_size=1)

print("Initializing Megatron Parallel States...")
from megatron.core import parallel_state
from nemo.collections.nlp.modules.common.megatron.megatron_init import fake_initialize_model_parallel

mp_initialized = False
if hasattr(parallel_state, 'model_parallel_is_initialized'):
    mp_initialized = parallel_state.model_parallel_is_initialized()

if not mp_initialized:
    try:
        fake_initialize_model_parallel(
            world_size=1, rank=0,
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=1
        )
    except Exception as e:
        print(f"NeMo fake init bypassed, using core Megatron init: {e}")
        try:
            parallel_state.initialize_model_parallel(
                tensor_model_parallel_size=1,
                pipeline_model_parallel_size=1,
                expert_model_parallel_size=1
            )
        except TypeError:
            parallel_state.initialize_model_parallel(
                tensor_model_parallel_size=1,
                pipeline_model_parallel_size=1
            )

print("Initializing PyTorch Lightning Trainer for inference...")
trainer = pl.Trainer(devices=1, accelerator='gpu', num_nodes=1)

checkpoint_path = "/workspace/bionemo_data/experiments/checkpoints/MolMIM.nemo"
print(f"Loading checkpoint from: {checkpoint_path}")

try:
    model = MolMIMModel.restore_from(checkpoint_path, trainer=trainer, strict=False)
except Exception as e:
    print(f"FATAL ERROR loading checkpoint: {e}")
    exit(1)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)
model.eval()

csv_path = "/project/resources/all_datasets_completed.csv"
molmim_csv = "/project/resources/all_datasets_molmim_domain_adaptation.csv"

print(f"Reading dataset from: {csv_path}")
try:
    df = pd.read_csv(csv_path)
except Exception as e:
    print(f"FATAL ERROR reading CSV: {e}")
    exit(1)

fingerprint_columns = [f"molmim_{i}" for i in range(512)]
for col in fingerprint_columns:
    if col not in df.columns:
        df[col] = np.nan

indices_to_process = df.index[df[fingerprint_columns].isna().any(axis=1)].tolist()
print(f"Found {len(indices_to_process)} rows requiring embeddings.")

batch_size = 100
tokenizer = model.tokenizer

def prepare_batch(smiles_list, tokenizer, device):
    """
    Translates SMILES text into tensors, strictly enforcing memory bounds.
    """
    bos = getattr(tokenizer, 'bos_id', None)
    eos = getattr(tokenizer, 'eos_id', None)
    pad_id = getattr(tokenizer, 'pad_id', 0)
    
    inputs = []
    for s in smiles_list:
        try:
            tokens = tokenizer.text_to_ids(s)
        except AttributeError:
            tokens = tokenizer.encode(s, add_special_tokens=False)
            
        # Strictly truncate tokens to prevent GPU index bounds crashes
        # 126 allows us to safely append BOS (1) and EOS (1) without exceeding 128
        if len(tokens) > 126:
            tokens = tokens[:126]
            
        if bos is not None: tokens = [bos] + tokens
        if eos is not None: tokens = tokens + [eos]
        
        inputs.append(torch.tensor(tokens, dtype=torch.long))
        
    enc_input = pad_sequence(inputs, batch_first=True, padding_value=pad_id).to(device)
    enc_mask = (enc_input != pad_id).long().to(device)
    
    return enc_input, enc_mask

# 4. Process the Batches
with torch.no_grad():
    for start_idx in range(0, len(indices_to_process), batch_size):
        batch_indices = indices_to_process[start_idx:start_idx + batch_size]
        batch_smiles = df.loc[batch_indices, "smile"].tolist()
        
        try:
            enc_input, enc_mask = prepare_batch(batch_smiles, tokenizer, device)
            
            # Forward Pass
            output = model.encode(enc_input, enc_mask)
            
            # Extract the tensor
            embeddings = output[0] if isinstance(output, tuple) else output
            
            # Handle MolMIM's pre-pooled output
            if len(embeddings.shape) == 3:
                if embeddings.shape[1] == 1:
                    # MolMIM inherently pooled the data. Therefore, squeeze out the middle dimension.
                    # Changes [100, 1, 512] -> [100, 512]
                    embeddings = embeddings.squeeze(1)
                else:
                    # Standard sequence fallback (if a different model is ever used)
                    mask_expanded = enc_mask.unsqueeze(-1).expand(embeddings.size()).float()
                    sum_embeddings = torch.sum(embeddings * mask_expanded, 1)
                    sum_mask = torch.clamp(mask_expanded.sum(1), min=1e-9)
                    embeddings = (sum_embeddings / sum_mask)
                
            embeddings = embeddings.cpu().numpy()
            
            for i, idx in enumerate(batch_indices):
                df.loc[idx, fingerprint_columns] = embeddings[i]
                
            print(f"Processed rows {start_idx} to {start_idx + len(batch_indices)}")
            
        except Exception as e:
            print(f"Error at batch starting with index {start_idx}: {e}")

# 5. Save Final CSV
print(f"\nSaving finalized embeddings to: {molmim_csv}")
df.to_csv(molmim_csv, index=False)
print("molmim_support_script.py execution complete.")
