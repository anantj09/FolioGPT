import os
import shutil
import urllib.request
from src.utils.common import read_yaml
from src.utils.logger import logger
from src.exception import CustomException
import sys

paths_config = read_yaml("configs/paths_config.yaml")
DATA_DIR = paths_config["data_dir"]
HAMLET_PATH = os.path.join(DATA_DIR, "hamlet.txt") # Keeping name consistent so other pipelines don't break!

# Reliable raw text sources for Shakespeare Complete/Tiny Works
SHAKESPEARE_URLS = [
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt", # Tiny Shakespeare (~1.1MB) - perfect sweet spot
    "https://raw.githubusercontent.com/dyer/word2vec/master/data/shakespeare.txt",              # Complete plays (~5.3MB)
    "https://www.gutenberg.org/cache/epub/100/pg100.txt"                                         # Gutenberg Complete cache
]

class DataCollection:
    def __init__(self):
        os.makedirs(DATA_DIR, exist_ok=True)

    def collect_data(self):
        try:
            logger.info("Starting programmatic Complete Shakespeare data collection")
            
            # If large file already exists, skip
            if os.path.exists(HAMLET_PATH) and os.path.getsize(HAMLET_PATH) > 500000:
                logger.info(f"Shakespeare corpus already downloaded at {HAMLET_PATH}. Skipping collection.")
                print(f"Shakespeare corpus already exists at {HAMLET_PATH} ({os.path.getsize(HAMLET_PATH) / 1024 / 1024:.2f} MB).")
                return HAMLET_PATH

            # Attempt download from raw mirrors
            for url in SHAKESPEARE_URLS:
                try:
                    logger.info(f"Attempting download from: {url}")
                    print(f"Downloading Shakespeare works from {url}...")
                    
                    req = urllib.request.Request(
                        url, 
                        headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'}
                    )
                    with urllib.request.urlopen(req, timeout=15) as response:
                        data = response.read().decode('utf-8')
                        
                    with open(HAMLET_PATH, 'w', encoding='utf-8') as f:
                        f.write(data)
                        
                    logger.info(f"Successfully downloaded Shakespeare dataset from: {url}")
                    print(f"Successfully saved Complete Shakespeare corpus to {HAMLET_PATH} ({len(data) / 1024 / 1024:.2f} MB).")
                    return HAMLET_PATH
                except Exception as url_err:
                    logger.warning(f"Download failed for {url}: {str(url_err)}")
            
            # Local Offline Fallback: If downloads failed, fallback to notebooks/hamlet.txt
            notebooks_path = "notebooks/hamlet.txt"
            if os.path.exists(notebooks_path):
                logger.info(f"Web downloads failed. Falling back to local copy from {notebooks_path}")
                shutil.copy(notebooks_path, HAMLET_PATH)
                print(f"Web downloads failed. Loaded local copy fallback to {HAMLET_PATH}.")
                return HAMLET_PATH
                
            raise FileNotFoundError("Could not download or locate any Shakespeare raw text corpus.")

        except Exception as e:
            raise CustomException(e, sys)

if __name__ == "__main__":
    collector = DataCollection()
    collector.collect_data()
