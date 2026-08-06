#!/bin/bash
set -e

# Default value for model
MODEL=""

# Parse command-line arguments
while [[ "$#" -gt 0 ]]; do
    case $1 in
        --model) MODEL="$2"; shift ;;
        *) echo "Unknown parameter passed: $1"; exit 1 ;;
    esac
    shift
done

# Ensure Anaconda/Miniconda command is available in the script
source $(conda info --base)/etc/profile.d/conda.sh

if [ "$MODEL" == "chemberta" ]; then
    echo "Starting ChemBERTa Pipeline..."
    
    # --- 1. Chemberta domain adaptation ---
    if ! conda env list | grep -q 'chemberta_env'; then
        echo "Environment 'chemberta_env' not found. Creating from chemberta_env.yml..."
        conda env create -f chemberta_env.yml
    fi

    echo "Activating chemberta_env..."
    conda activate chemberta_env

    echo "Running ChemBERTa Domain Adaptation..."
    python src_domain_adaptation/chemberta_domain_adaptation.py

    echo "Deactivating chemberta_env..."
    conda deactivate

    # --- 2. Downstream Pipeline Phase ---
    echo "Activating pytorch+_env master environment..."
    conda activate pytorch+_env 

    echo "Running downstream pipeline..."
    python main_domain_adaptation.py --model chemberta

    echo "Deactivating pytorch+_env..."
    conda deactivate

elif [ "$MODEL" == "molformer" ]; then
    echo "Starting MoLFormer Pipeline..."
    
    # --- 1. MoLFormer domain adaptation ---
    if ! conda env list | grep -q 'molformer_env'; then
        echo "Environment 'molformer_env' not found. Creating from molformer_env.yml..."
        conda env create -f molformer_env.yml
    fi

    echo "Activating molformer_env..."
    conda activate molformer_env

    echo "Running MoLFormer Domain Adaptation..."
    python src_domain_adaptation/molformer_domain_adaptation.py

    echo "Deactivating molformer_env..."
    conda deactivate

    # --- 2. Downstream Pipeline Phase ---
    echo "Activating pytorch+_env master environment..."
    conda activate pytorch+_env 

    echo "Running downstream pipeline..."
    python main_domain_adaptation.py --model molformer

    echo "Deactivating pytorch+_env..."
    conda deactivate

elif [ "$MODEL" == "molmim" ]; then
    echo "Starting MolMIM Pipeline via BioNeMo Docker..."
    
    # 1. Dynamically find the script's directory and set the workspace path
    SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
    WORKSPACE="$SCRIPT_DIR/molmim_workspace"

    # 2. Create the workspace folder if it doesn't exist (prevents root permission errors)
    mkdir -p "$WORKSPACE"

    echo "Workspace set to: $WORKSPACE"

   # --- 3. Automated NGC Authentication ---
    echo "NVIDIA NGC API Key is required to pull the BioNeMo framework."
    echo "Please paste your API Key and press Enter (input will be hidden):"
    read -s NGC_KEY
    echo ""
    
    echo "Please enter your NVIDIA NGC Organization ID (the numeric ID from your NGC account, e.g., 0989347506229883):"
    read NGC_ORG
    echo ""
    
    echo "Authenticating with NVIDIA Container Registry (nvcr.io)..."
    echo "$NGC_KEY" | docker login nvcr.io -u '$oauthtoken' --password-stdin
    echo "Login successful!"

    # --- 4. Pulling the Container (v1.3) ---
    echo "Pulling BioNeMo Framework v1.3 (Will skip download if already cached)..."
    docker pull nvcr.io/nvidia/clara/bionemo-framework:1.3

    # --- 5. Downloading the Model Weights ---
    echo "Fetching molmim_70m_24_3 base weights via NGC CLI..."
    
    docker run -i --rm \
      -v "$WORKSPACE:/workspace/bionemo_data" \
      nvcr.io/nvidia/clara/bionemo-framework:1.3 bash << EOF
cd /workspace/bionemo_data
mkdir -p models

# Download and unzip NGC CLI if it doesn't already exist
if [ ! -d "ngc-cli" ] || [ ! -f "ngc-cli/ngc" ]; then
    echo "Downloading NGC CLI tool..."
    wget -O ngccli_linux.zip https://ngc.nvidia.com/downloads/ngccli_linux.zip
    unzip -q -o ngccli_linux.zip
    chmod +x ngc-cli/ngc
fi

echo "Authenticating NGC CLI..."
# Pipe the API key, output format (ascii), the user's Org ID, and two empty 'Enters' for Team and Workspace
echo -e "${NGC_KEY}\nascii\n${NGC_ORG}\n\n" | ./ngc-cli/ngc config set

echo "Downloading MolMIM 1.3 weights..."
./ngc-cli/ngc registry model download-version "nvidia/clara/molmim:1.3" --dest /workspace/bionemo_data/models

# Clean up the config file for security
rm -f ~/.ngc/config
EOF
    
    # --- 6. Preprocessing the Dataset ---
    echo "Running preprocess.py to validate SMILES and build dataset splits..."
    
    docker run -i --rm \
      -v "$WORKSPACE:/workspace/bionemo_data" \
      -v "$SCRIPT_DIR/resources:/resources" \
      -v "$SCRIPT_DIR/src_domain_adaptation:/src_domain_adaptation" \
      nvcr.io/nvidia/clara/bionemo-framework:1.3 bash << 'EOF'
python /src_domain_adaptation/preprocess.py
EOF


    # --- 7. Fine-Tuning Phase (Docker) ---
    echo "Starting up BioNeMo container and executing pretrain.py..."
    
    docker run -i --rm --gpus all \
      --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 \
      -v "$WORKSPACE:/workspace/bionemo_data" \
      nvcr.io/nvidia/clara/bionemo-framework:1.3 bash << 'EOF'
python /workspace/bionemo/examples/molecule/molmim/pretrain.py \
  --config-name=molmim_70m_24_3 \
  restore_from_path=/workspace/bionemo_data/models/molmim_v1.3/molmim_70m_24_3.nemo \
  model.data.dataset_path=/workspace/bionemo_data/dataset \
  model.data.dataset.train=data.csv \
  model.data.dataset.val=data.csv \
  model.data.dataset.test=data.csv \
  model.data.index_mapping_dir=/workspace/bionemo_data/fresh_index \
  trainer.devices=1 \
  trainer.num_nodes=1 \
  trainer.max_epochs=10 \
  model.micro_batch_size=1 \
  model.global_batch_size=1 \
  model.data.data_impl_kwargs.csv_mmap.data_col=0 \
  model.data.data_impl_kwargs.csv_mmap.header_lines=0 \
  model.data.num_workers=0 \
  model.data.data_impl_kwargs.csv_mmap.workers=1 \
  model.data.canonicalize_target_smile=False \
  model.data.canonicalize_encoder_input=False \
  model.data.canonicalize_decoder_output=False \
  trainer.limit_val_batches=0 \
  trainer.num_sanity_val_steps=0 \
  exp_manager.explicit_log_dir=/workspace/bionemo_data/experiments \
  exp_manager.create_wandb_logger=False
EOF

    echo "Docker domain adaptation container destroyed."

    # --- 8. Downstream Pipeline Phase ---
    echo "Activating downstream environment..."
    conda activate pytorch+_env 

    echo "Running downstream pipeline..."
    python main_domain_adaptation.py --model molmim

    echo "Deactivating pytorch+_env..."
    conda deactivate
    
    

else
    echo "Error: Please specify a valid model using --model [chemberta|molformer|molmim]"
    exit 1
fi