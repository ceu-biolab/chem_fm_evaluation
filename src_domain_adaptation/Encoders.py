import torch
import os
import requests
import glob
import docker
import time
import subprocess

import pandas as pd
import numpy as np

from unimol_tools import UniMolRepr
from transformers import AutoTokenizer, AutoModel


class GenerateEmbeddings:
    def __init__(self, target_model):
        
        if target_model == "chemberta":
            self.generate_chemberta_embeddings()
        elif target_model == "molformer":
            self.generate_molformer_embeddings()
        elif target_model == "molmim":
            self.generate_molmim_embeddings()
        else:
            print(f"Unknown model requested: {target_model}")

   

    def generate_chemberta_embeddings(self):
        """
        Generate ChemBERTa embeddings using the DeepChem/ChemBERTa-100M-MLM model.
        Reads from 'resources/all_datasets_completed.csv' and saves to 'resources/all_datasets_chemberta.csv'.
        """
        # Full filepath to save the chemberta embeddings
        chemberta_csv = "resources/all_datasets_chemberta_domain_adaptation.csv"

        # Check if the file was already generated
        if os.path.exists(chemberta_csv):
            return

        # Load tokenizer and model (768 features) from https://huggingface.co/DeepChem/models
        model_name = "./domain_adaptation/chemberta/models/chemberta_domain_adaptation_best_model"
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModel.from_pretrained(model_name)

        # Move to GPU if available
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)

        # Define file path
        csv_path = "resources/all_datasets_completed.csv"

        # Load the CSV file into a pandas DataFrame
        df = pd.read_csv(csv_path)

        # Check if embedding columns already exist, create only if they don't
        embedding_columns = [f"chemberta_{i}" for i in range(768)]
        existing_columns = set(df.columns)
        missing_columns = [col for col in embedding_columns if col not in existing_columns]

        if missing_columns:
            for col in missing_columns:
                df[col] = np.nan  # Initialize missing columns with NaN

        # Find rows that need computation (any NaN in embedding columns)
        rows_to_compute = df[df[embedding_columns].isna().any(axis=1)].index.tolist()
        if not rows_to_compute:
            print("All embeddings already computed.")
            return

        # Get SMILES for rows that need computation
        smiles_to_compute = df.loc[rows_to_compute, 'smile'].tolist()

        # Compute embeddings in batches
        batch_size = 32  # Adjust based on GPU memory
        embeddings = []
        failed_indices = []

        for i in range(0, len(smiles_to_compute), batch_size):
            batch_smiles = smiles_to_compute[i:i + batch_size]
            batch_indices = rows_to_compute[i:i + batch_size]

            try:
                batch_embeddings = self._get_chemberta_batch_embeddings(tokenizer, model, device, batch_smiles)
                embeddings.extend(batch_embeddings)
            except Exception as e:
                print(f"Error computing batch starting at index {i}: {e}")
                for j, smile in enumerate(batch_smiles):
                    try:
                        # Fallback to single computation
                        single_embedding = self._get_chemberta_batch_embeddings(tokenizer, model, device, [smile])
                        embeddings.extend(single_embedding)
                    except Exception as single_e:
                        print(f"Error computing embedding for SMILE '{smile}' at row {batch_indices[j]}: {single_e}")
                        failed_indices.append(batch_indices[j])

        # Fill the embeddings
        if embeddings:
            embeddings = np.array(embeddings)
            fill_indices = [idx for idx in rows_to_compute if idx not in failed_indices]

            emb_df = pd.DataFrame(
                embeddings[:len(fill_indices)],
                index=fill_indices,
                columns=embedding_columns
            )
            df.loc[fill_indices, embedding_columns] = emb_df

        # Drop failed rows
        if failed_indices:
            df = df.drop(failed_indices)
            print(f"Dropped {len(failed_indices)} rows due to computation errors.")

        # Save the updated DataFrame back to the CSV
        df.to_csv(chemberta_csv, index=False)
        print(f"Updated CSV with embeddings saved to {chemberta_csv}")

    @staticmethod
    def _get_chemberta_batch_embeddings(tokenizer, model, device, smiles_list):
        """
        Generate molecular embeddings for a batch of SMILES strings using ChemBERTa.

        Args:
            tokenizer (AutoTokenizer): The tokenizer for ChemBERTa.
            model (AutoModel): The ChemBERTa model.
            device (torch.device): The device to run the model on.
            smiles_list (list): List of SMILES strings.

        Returns:
            np.ndarray: Array of embeddings with shape (batch_size, 768).
        """
        inputs = tokenizer(smiles_list, return_tensors="pt", padding=True, truncation=True, max_length=512)
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs)
            hidden_states = outputs.last_hidden_state  # (batch, seq_len, 768)

        pool_emb = hidden_states[:, 0, :]  # (batch, 768)

        return pool_emb.cpu().numpy()  # directly as ndarray

    def generate_molformer_embeddings(self):
        """
        Generate MoLFormer embeddings using the ibm/MoLFormer-XL-both-10pct model.
        Reads from 'resources/all_datasets_completed.csv' and saves to 'resources/all_datasets_molformer.csv'.
        """
        # Full filepath to save the molformer embeddings
        molformer_csv = "resources/all_datasets_molformer_domain_adaptation.csv"

        # Check if the file was already generated
        if os.path.exists(molformer_csv):
            return

        # Load tokenizer and model from https://huggingface.co/ibm/MoLFormer-XL-both-10pct
        model_name = "./domain_adaptation/molformer/models/molformer_domain_adaptation_best_model"
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        model = AutoModel.from_pretrained(model_name, deterministic_eval=True, trust_remote_code=True)

        # Move to GPU if available
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)

        # Define file path
        csv_path = "resources/all_datasets_completed.csv"

        # Load the CSV file into a pandas DataFrame
        df = pd.read_csv(csv_path)

        # MoLFormer-XL output dimension is 768 (same as ChemBERTa for consistency)
        embedding_columns = [f"molformer_{i}" for i in range(768)]
        existing_columns = set(df.columns)
        missing_columns = [col for col in embedding_columns if col not in existing_columns]

        if missing_columns:
            for col in missing_columns:
                df[col] = np.nan  # Initialize missing columns with NaN

        # Find rows that need computation (any NaN in embedding columns)
        rows_to_compute = df[df[embedding_columns].isna().any(axis=1)].index.tolist()
        if not rows_to_compute:
            print("All embeddings already computed.")
            return

        # Get SMILES for rows that need computation
        smiles_to_compute = df.loc[rows_to_compute, 'smile'].tolist()

        # Compute embeddings in batches
        batch_size = 32  # Adjust based on GPU memory
        embeddings = []
        failed_indices = []

        for i in range(0, len(smiles_to_compute), batch_size):
            batch_smiles = smiles_to_compute[i:i + batch_size]
            batch_indices = rows_to_compute[i:i + batch_size]

            try:
                batch_embeddings = self._get_molformer_batch_embeddings(tokenizer, model, device, batch_smiles)
                embeddings.extend(batch_embeddings)
            except Exception as e:
                print(f"Error computing batch starting at index {i}: {e}")
                for j, smile in enumerate(batch_smiles):
                    try:
                        # Fallback to single computation
                        single_embedding = self._get_molformer_batch_embeddings(tokenizer, model, device, [smile])
                        embeddings.extend(single_embedding)
                    except Exception as single_e:
                        print(f"Error computing embedding for SMILE '{smile}' at row {batch_indices[j]}: {single_e}")
                        failed_indices.append(batch_indices[j])

        # Fill the embeddings
        if embeddings:
            embeddings = np.array(embeddings)
            fill_indices = [idx for idx in rows_to_compute if idx not in failed_indices]

            emb_df = pd.DataFrame(
                embeddings[:len(fill_indices)],
                index=fill_indices,
                columns=embedding_columns
            )
            df.loc[fill_indices, embedding_columns] = emb_df

        # Drop failed rows
        if failed_indices:
            df = df.drop(failed_indices)
            print(f"Dropped {len(failed_indices)} rows due to computation errors.")

        # Save the updated DataFrame back to the CSV
        df.to_csv(molformer_csv, index=False)
        print(f"Updated CSV with embeddings saved to {molformer_csv}")

    @staticmethod
    def _get_molformer_batch_embeddings(tokenizer, model, device, smiles_list):
        """
        Generate molecular embeddings for a batch of SMILES strings using MoLFormer-XL.

        Args:
            tokenizer (AutoTokenizer): The tokenizer for MoLFormer.
            model (AutoModel): The MoLFormer model.
            device (torch.device): The device to run the model on.
            smiles_list (list): List of SMILES strings.

        Returns:
            np.ndarray: Array of embeddings with shape (batch_size, 768).
        """
        inputs = tokenizer(smiles_list, return_tensors="pt", padding=True, truncation=True, max_length=512)
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs)
            pool_emb = outputs.pooler_output  # (batch, 768)

        return pool_emb.cpu().numpy()  # directly as ndarray

    ################################- MOLMIM DOMAIN ADAPTATION-########################################
    def generate_molmim_embeddings(self):
        """
        Executes the Fine-Tuned MolMIM model by spinning up the BioNeMo 1.3 container,
        mounting the local project files, and running the support script.
        """
        molmim_csv = "resources/all_datasets_molmim_domain_adaptation.csv"
                     
        
        if os.path.exists(molmim_csv):
            print(f"Embeddings already exist at {molmim_csv}")
            return
            
        self._check_no_smile_exceeds_128_characters()

        print("Starting BioNeMo 1.3 container to generate custom embeddings...")
        import docker
        client = docker.from_env()
        
        project_dir = os.path.abspath(".") 
        # Dynamically set the workspace to match the bash script's location
        molmim_workspace = os.path.join(project_dir, "molmim_workspace")

        bionemo_ulimits = [
            docker.types.Ulimit(name='memlock', soft=-1, hard=-1),
            docker.types.Ulimit(name='stack', soft=67108864, hard=67108864)
        ]

        try:
            # Updated to point to src_domain_adaptation
            diagnostic_command = (
                "echo '🚀 Step 1: BASH Entrypoint successfully hijacked!' && "
                "echo '📂 Step 2: Checking if support script exists:' && "
                "ls -la /project/src_domain_adaptation/ && "
                "echo '🧠 Step 3: Launching Python Engine...' && "
                "python -u /project/src_domain_adaptation/molmim_support_script.py"
            )

            container = client.containers.run(
                image='nvcr.io/nvidia/clara/bionemo-framework:1.3',
                entrypoint="/bin/bash",    
                command=["-c", diagnostic_command],
                runtime='nvidia',
                detach=True,
                ipc_mode='host',
                ulimits=bionemo_ulimits,
                volumes={
                    project_dir: {'bind': '/project', 'mode': 'rw'},
                    molmim_workspace: {'bind': '/workspace/bionemo_data', 'mode': 'ro'}
                },
                environment={
                    'CUDA_VISIBLE_DEVICES': '0'
                },
                shm_size='2g'
            )
            
            print("⏳ Container is running. Waiting for embedding generation to finish...")
            
            result = container.wait()
            logs = container.logs().decode('utf-8')
            container.remove()
            
            print("\n--- Container Output Logs ---")
            print(logs)
            print("----------------------------\n")
            
            if result['StatusCode'] != 0:
                print(f"❌ Container exited with error code {result['StatusCode']}")
            else:
                self._remove_nans_from_csv("resources/all_datasets_completed.csv")
                print("✅ MolMIM embedding generation pipeline completed successfully.")
            
        except Exception as e:
            print(f"❌ Failed to start MolMIM container: {e}")
    ################################- MOLMIM DOMAIN ADAPTATION-########################################

    @staticmethod
    def _check_no_smile_exceeds_128_characters():
        """
        Remove rows from 'resources/all_datasets_completed.csv' where SMILES exceed 128 characters.
        """
        # Define file path
        csv_path = "resources/all_datasets_completed.csv"
        # Load the CSV file into a pandas DataFrame
        df = pd.read_csv(csv_path)
        # Remove rows where the length of the string in the 'smile' column exceeds 128
        df = df[df['smile'].str.len() <= 128]
        # Save the updated DataFrame back to the CSV
        df.to_csv(csv_path, index=False)
        print(f"Removed long smiles that trigger an error within the Docker")
        print("Final len", len(df))

    @staticmethod
    def _get_molmim_fingerprint(self, session, api_url, headers, smiles):
        """Send SMILES batch to the local MolMIM endpoint and return embeddings."""
        payload = {"sequences": smiles}
        response = session.post(api_url, headers=headers, json=payload, timeout=300)
        response.raise_for_status()
        data = response.json()
        embeddings = data.get("embeddings", [])
        if not embeddings:
            raise ValueError("No embeddings returned from MolMIM response.")
        return [np.array(e) for e in embeddings]

    def copy_alvadesc_fingerprints(self):
        """
        Copy Alvadesc fingerprints from individual dataset files into 'resources/all_datasets_completed.csv'.
        """
        # Full filepath to save the molmim embeddings
        fingerprints_csv = "resources/all_datasets_fingerprints.csv"

        # Check if the file was already generated
        if os.path.exists(fingerprints_csv):
            return

        csv_path = "resources/all_datasets_completed.csv"
        df = pd.read_csv(csv_path)

        # Ensure fingerprint columns exist (V1 to V2214)
        fingerprint_columns = [f"V{i}" for i in range(1, 2215)]
        for col in fingerprint_columns:
            if col not in df.columns:
                df[col] = np.nan

        # Define the dataset files and their matching columns
        dataset_files = {
            'allccs': {'file': 'resources/allccs.csv', 'match_col': 'InChI'},
            'ccsbase': {'file': 'resources/ccsbase.csv', 'match_col': 'smi'},
            'metlinccs1': {'file': 'resources/metlinccs1.csv', 'match_col': 'inchi'},
            'metlinccs2': {'file': 'resources/metlinccs2.csv', 'match_col': 'InChI'},
            'mobility': {'file': 'resources/mobility.csv', 'match_col': 'inchi'},
            'smrt': {'file': 'resources/smrt.csv', 'match_col': 'inchi'}
        }

        # Load each source dataset once
        source_dfs = {}
        for dataset, info in dataset_files.items():
            if os.path.exists(info['file']):
                source_dfs[dataset] = pd.read_csv(info['file'])
            else:
                print(f"Warning: File {info['file']} not found. Skipping dataset {dataset}.")

        # Process each row in all_datasets.csv
        for idx, row in df.iterrows():
            dataset = row['dataset']
            if dataset not in dataset_files:
                print(f"Skipping row {idx}: Unknown dataset {dataset}")
                continue

            if dataset not in source_dfs:
                print(f"Skipping row {idx}: Source data for {dataset} not loaded")
                continue

            source_df = source_dfs[dataset]
            match_col = dataset_files[dataset]['match_col']
            match_value = row['inchi'] if 'inchi' in match_col.lower() else row['smile']

            if pd.isna(match_value):
                print(f"Skipping row {idx}: Match value ({match_col}) is NaN")
                continue

            # Find matching row in source
            match_row = source_df[source_df[match_col] == match_value]
            if match_row.empty:
                print(f"No match found for row {idx} in {dataset} using {match_col}={match_value}")
                continue

            # Assume first match if multiple (though should be unique)
            match_row = match_row.iloc[0]

            if dataset == 'smrt':
                # Shift V0 to V2213 to V1 to V2214
                fp_values = [match_row.get(f"V{i}", np.nan) for i in range(0, 2214)]
            else:
                # Standard V1 to V2214
                fp_values = [match_row.get(f"V{i}", np.nan) for i in range(1, 2215)]

            # Update the DataFrame
            df.loc[idx, fingerprint_columns] = fp_values
            print(f"Copied fingerprints for row {idx} from {dataset}")

        # Save the updated DataFrame
        df.to_csv(fingerprints_csv, index=False)
        print(f"Updated CSV with fingerprints saved to {fingerprints_csv}")

        self._remove_nans_from_csv(fingerprints_csv)

    @staticmethod
    def _remove_nans_from_csv(csv_path):
        """
        Remove rows from the given CSV that contain 5 or more NaNs.

        Args:
            csv_path (str): Path to the CSV file to clean.
        """
        # Read the file
        df = pd.read_csv(csv_path)

        # Count the number of rows
        rows_init = len(df)

        # Delete row whose embedding was not generated (contain 5 NaNs or more)
        df = df.dropna(thresh=len(df.columns) - 5)

        # Overwrite the original file with the cleaned DataFrame
        df.to_csv(csv_path, index=False)

        # Count the number of deleted rows
        number_of_deleted_rows = rows_init - len(df)

        # Print the number of deleted rows
        print(f"Deleting {number_of_deleted_rows} rows from {csv_path}")

