import os
from huggingface_hub import hf_hub_download

# Hugging Face Model Repository ID containing the heavy binary weights
REPO_ID = "anantj09/FolioGPT"

# Mapping of file paths in the HF Model Hub to their required local workspace directories
FILES_TO_DOWNLOAD = [
    # Stacked Keras Model checkpoints
    ("models/LSTM.keras", "artifacts/models/LSTM.keras"),
    ("models/GRU.keras", "artifacts/models/GRU.keras"),
    ("models/CNN.keras", "artifacts/models/CNN.keras"),
    
    # Vocabulary Tokenizer Pickles
    ("tokenizer/tokenizer.pkl", "artifacts/tokenizer/tokenizer.pkl"),
    ("tokenizer/max_sequence_len.pkl", "artifacts/tokenizer/max_sequence_len.pkl"),
    
    # Fine-Tuned DistilGPT2 PyTorch Weights & Configurations
    ("distilgpt2_model/config.json", "artifacts/distilgpt2_model/config.json"),
    ("distilgpt2_model/generation_config.json", "artifacts/distilgpt2_model/generation_config.json"),
    ("distilgpt2_model/model.safetensors", "artifacts/distilgpt2_model/model.safetensors"),
    ("distilgpt2_model/special_tokens_map.json", "artifacts/distilgpt2_model/special_tokens_map.json"),
    ("distilgpt2_model/tokenizer.json", "artifacts/distilgpt2_model/tokenizer.json"),
    ("distilgpt2_model/tokenizer_config.json", "artifacts/distilgpt2_config.json"), # fallback mapped
    ("distilgpt2_model/vocab.json", "artifacts/distilgpt2_model/vocab.json"),
    ("distilgpt2_model/merges.txt", "artifacts/distilgpt2_model/merges.txt"),
]

def download_all_models():
    """
    Scans the local artifacts directory. If model weights are missing (such as inside 
    a fresh Hugging Face Space Docker container), it downloads them with progress bars.
    """
    print(f"[*] Scanning FolioGPT model registry from HF Model Hub: {REPO_ID}")
    
    for hf_filename, local_path in FILES_TO_DOWNLOAD:
        if not os.path.exists(local_path):
            print(f"[>] Downloading: {hf_filename} -> {local_path}")
            os.makedirs(os.path.dirname(local_path), exist_ok=True)
            try:
                # High-speed download with automatic caching and progress bars
                hf_hub_download(
                    repo_id=REPO_ID, 
                    filename=hf_filename,
                    local_dir="artifacts",
                    local_dir_use_symlinks=False
                )
                print(f"[+] Successfully downloaded: {hf_filename}")
            except Exception as e:
                print(f"[!] Error downloading {hf_filename}: {str(e)}")
        else:
            print(f"[+] Already exists locally: {local_path}")

if __name__ == "__main__":
    download_all_models()
