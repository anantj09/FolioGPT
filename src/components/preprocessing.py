import os
import sys
import joblib
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
import tensorflow as tf

from src.utils.common import read_yaml
from src.utils.logger import logger
from src.exception import CustomException

paths_config = read_yaml("configs/paths_config.yaml")
DATA_DIR = paths_config["data_dir"]
TOKENIZER_DIR = paths_config["tokenizer_dir"]
HAMLET_PATH = os.path.join(DATA_DIR, "hamlet.txt")

class DataPreprocessing:
    def __init__(self):
        os.makedirs(TOKENIZER_DIR, exist_ok=True)
        self.tokenizer_path = os.path.join(TOKENIZER_DIR, "tokenizer.pkl")
        self.max_len_path = os.path.join(TOKENIZER_DIR, "max_sequence_len.pkl")

    def preprocess_dataset(self):
        try:
            logger.info("Starting dataset preprocessing...")
            
            # Read Hamlet/Complete Shakespeare text
            if not os.path.exists(HAMLET_PATH):
                raise FileNotFoundError(f"Corpus not found at {HAMLET_PATH}. Run data collection first.")
                
            with open(HAMLET_PATH, "r", encoding='utf-8') as f:
                text = f.read().lower()

            logger.info("Fitting tokenizer on raw text")
            tokenizer = Tokenizer()
            tokenizer.fit_on_texts([text])
            total_words = len(tokenizer.word_index) + 1
            
            # Save Keras tokenizer to file
            joblib.dump(tokenizer, self.tokenizer_path)
            logger.info(f"Keras tokenizer saved successfully to {self.tokenizer_path}")

            logger.info("Generating n-gram input sequences from text lines")
            input_sequences = []
            
            # Subsample lines or limit lines if text is extremely huge to keep local CPU/GPU training super fast
            # Tiny Shakespeare is ~40,000 lines. Processing all lines takes about 10 seconds.
            lines = text.split("\n")
            
            for line in lines:
                token_list = tokenizer.texts_to_sequences([line])[0]
                for i in range(1, len(token_list)):
                    n_gram_sequence = token_list[:i+1]
                    input_sequences.append(n_gram_sequence)

            if len(input_sequences) == 0:
                raise ValueError("Generated 0 input sequences. Ensure dataset is not empty.")

            max_sequence_len = max([len(x) for x in input_sequences])
            
            # Limit max sequence length to 50 to prevent huge redundant zero-padding
            max_sequence_len = min(max_sequence_len, 50)
            
            # Save max sequence length
            joblib.dump(max_sequence_len, self.max_len_path)
            logger.info(f"Max sequence length is {max_sequence_len}. Saved to {self.max_len_path}")

            # Padding sequences
            logger.info("Padding n-gram sequences...")
            input_sequences = np.array(
                pad_sequences(input_sequences, maxlen=max_sequence_len, padding='pre')
            )

            # Split into inputs X and targets Y
            logger.info("Extracting X features and 1D integer targets y (sparse categorical format)")
            x, y = input_sequences[:, :-1], input_sequences[:, -1]
            # Bypassing tf.keras.utils.to_categorical to save ~10GB of RAM!

            # Train test split
            logger.info("Splitting inputs into train and validation sets (split=0.2, seed=14)")
            X_train, X_test, y_train, y_test = train_test_split(
                x, y, test_size=0.2, random_state=14
            )

            logger.info(f"Preprocessing completed. Train shape: {X_train.shape}, Test shape: {X_test.shape}")
            print("Dataset successfully tokenized, padded, and split in sparse memory-efficient format.")
            
            return X_train, X_test, y_train, y_test, total_words, max_sequence_len

        except Exception as e:
            raise CustomException(e, sys)
