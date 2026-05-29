import os
import sys
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling
)

from src.utils.common import read_yaml
from src.utils.logger import logger
from src.exception import CustomException

paths_config = read_yaml("configs/paths_config.yaml")
training_config = read_yaml("configs/training_config.yaml")
model_config = read_yaml("configs/model_config.yaml")

MODEL_NAME = model_config["distilgpt2"]["model_name"]
TRANSFORMER_MODEL_DIR = paths_config["transformer_model_dir"]

class TransformerModelTuner:
    def __init__(self):
        self.learning_rate = training_config["distilgpt2_training"]["learning_rate"]
        self.epochs = training_config["distilgpt2_training"]["epochs"]
        self.batch_size = training_config["distilgpt2_training"]["batch_size"]
        self.weight_decay = training_config["distilgpt2_training"]["weight_decay"]

    def fine_tune_model(self, raw_text_path):
        try:
            logger.info("Initializing DistilGPT2 fine-tuning process")
            print("Preparing DistilGPT2 for transfer learning on Hamlet corpus...")

            if not os.path.exists(raw_text_path):
                raise FileNotFoundError(f"Raw text corpus not found at {raw_text_path}")

            # Read raw text lines
            logger.info(f"Loading Hamlet text from {raw_text_path}")
            with open(raw_text_path, "r", encoding="utf-8") as f:
                lines = [line.strip() for line in f.read().split("\n") if len(line.strip()) > 5]

            logger.info(f"Loaded {len(lines)} cleaned text lines for GPT dataset mapping")
            dataset = Dataset.from_dict({"text": lines})

            # Load pre-trained tokenizer and model
            logger.info(f"Downloading pre-trained tokenizer: {MODEL_NAME}")
            tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
            tokenizer.pad_token = tokenizer.eos_token

            logger.info(f"Downloading pre-trained causal model: {MODEL_NAME}")
            model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)

            # Tokenization function
            def tokenize_function(examples):
                return tokenizer(examples["text"], truncation=True, max_length=128)

            logger.info("Tokenizing Hugging Face dataset")
            tokenized_dataset = dataset.map(
                tokenize_function,
                batched=True,
                remove_columns=["text"]
            )

            # Setup data collator for causal language modeling (mlm=False)
            data_collator = DataCollatorForLanguageModeling(
                tokenizer=tokenizer,
                mlm=False
            )

            # Define Training Arguments
            logger.info("Setting up HF training arguments")
            training_args = TrainingArguments(
                output_dir="./tmp/distilgpt2_checkpoints",
                overwrite_output_dir=True,
                num_train_epochs=self.epochs,
                per_device_train_batch_size=self.batch_size,
                learning_rate=self.learning_rate,
                weight_decay=self.weight_decay,
                logging_steps=20,
                save_strategy="no",       # Save only at the end
                report_to="none",         # Disable external tracking integrations
                log_level="error"
            )

            # Create Trainer instance
            logger.info("Initializing Hugging Face Trainer")
            trainer = Trainer(
                model=model,
                args=training_args,
                train_dataset=tokenized_dataset,
                data_collator=data_collator
            )

            # Train/fine-tune
            logger.info("Starting DistilGPT2 fine-tuning...")
            print("Fine-tuning DistilGPT2 (this might take a couple of minutes)...")
            trainer.train()
            logger.info("Fine-tuning completed successfully")

            # Save model and tokenizer
            os.makedirs(TRANSFORMER_MODEL_DIR, exist_ok=True)
            model.save_pretrained(TRANSFORMER_MODEL_DIR)
            tokenizer.save_pretrained(TRANSFORMER_MODEL_DIR)
            
            logger.info(f"Fine-tuned model and tokenizer saved to {TRANSFORMER_MODEL_DIR}")
            print(f"DistilGPT2 successfully fine-tuned and saved to {TRANSFORMER_MODEL_DIR}.")
            
            return TRANSFORMER_MODEL_DIR

        except Exception as e:
            raise CustomException(e, sys)
