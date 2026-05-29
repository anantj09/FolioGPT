import os
import sys
import joblib
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

from src.utils.common import read_yaml
from src.utils.logger import logger
from src.exception import CustomException

paths_config = read_yaml("configs/paths_config.yaml")
MODELS_DIR = paths_config["models_dir"]
TOKENIZER_DIR = paths_config["tokenizer_dir"]
TRANSFORMER_MODEL_DIR = paths_config["transformer_model_dir"]

class UnifiedPredictionPipeline:
    # Caches to persist models/tokenizers in memory across queries
    _loaded_models = {}
    _keras_tokenizer = None
    _max_sequence_len = None
    _transformer_tokenizer = None

    def __init__(self):
        self.load_keras_resources()

    def load_keras_resources(self):
        try:
            if UnifiedPredictionPipeline._keras_tokenizer is None:
                tokenizer_path = os.path.join(TOKENIZER_DIR, "tokenizer.pkl")
                if os.path.exists(tokenizer_path):
                    logger.info("Loading Keras tokenizer from disk")
                    UnifiedPredictionPipeline._keras_tokenizer = joblib.load(tokenizer_path)
                else:
                    logger.warning("Keras tokenizer pickle not found. Run training first.")
            
            if UnifiedPredictionPipeline._max_sequence_len is None:
                max_len_path = os.path.join(TOKENIZER_DIR, "max_sequence_len.pkl")
                if os.path.exists(max_len_path):
                    logger.info("Loading max sequence length from disk")
                    UnifiedPredictionPipeline._max_sequence_len = joblib.load(max_len_path)
                else:
                    logger.warning("Max sequence length pickle not found. Run training first.")
        except Exception as e:
            raise CustomException(e, sys)

    def load_model_on_demand(self, model_name):
        """
        Dynamically loads the chosen model into cache memory if not already present.
        """
        try:
            if model_name in UnifiedPredictionPipeline._loaded_models:
                return UnifiedPredictionPipeline._loaded_models[model_name]

            if model_name in ["LSTM", "GRU", "CNN"]:
                model_path = os.path.join(MODELS_DIR, f"{model_name}.keras")
                if not os.path.exists(model_path):
                    raise FileNotFoundError(f"{model_name} model weights file not found at {model_path}")
                
                logger.info(f"Lazy loading Keras model: {model_name}")
                model = load_model(model_path)
                UnifiedPredictionPipeline._loaded_models[model_name] = model
                return model

            elif model_name == "DistilGPT2":
                if not os.path.exists(TRANSFORMER_MODEL_DIR):
                    raise FileNotFoundError(f"DistilGPT2 model dir not found at {TRANSFORMER_MODEL_DIR}")
                
                logger.info("Lazy loading fine-tuned DistilGPT2 tokenizer and model")
                from transformers import AutoTokenizer, AutoModelForCausalLM
                import torch

                tokenizer = AutoTokenizer.from_pretrained(TRANSFORMER_MODEL_DIR)
                model = AutoModelForCausalLM.from_pretrained(TRANSFORMER_MODEL_DIR)
                
                UnifiedPredictionPipeline._transformer_tokenizer = tokenizer
                UnifiedPredictionPipeline._loaded_models["DistilGPT2"] = model
                return model

            else:
                raise ValueError(f"Unsupported next-word architecture: {model_name}")

        except Exception as e:
            raise CustomException(e, sys)

    def predict_next_words(self, prompt, model_name="GRU"):
        """
        Predicts top 3 candidate words following the provided prompt.
        Returns a list of dictionaries with 'word' and 'confidence'.
        """
        try:
            logger.info(f"Inference query: '{prompt}' using model: {model_name}")
            model = self.load_model_on_demand(model_name)
            
            cleaned_prompt = prompt.lower().strip()
            
            if model_name in ["LSTM", "GRU", "CNN"]:
                tokenizer = UnifiedPredictionPipeline._keras_tokenizer
                max_len = UnifiedPredictionPipeline._max_sequence_len

                if tokenizer is None or max_len is None:
                    return [{"word": "[Run Training]", "confidence": 1.0}]

                # Tokenize inputs
                token_list = tokenizer.texts_to_sequences([cleaned_prompt])[0]
                
                # left-truncate prompt if it exceeds max sequence capacity
                if len(token_list) >= max_len:
                    token_list = token_list[-(max_len - 1):]
                    
                # Pad inputs pre-sequence
                padded_input = pad_sequences([token_list], maxlen=max_len - 1, padding='pre')
                
                # Predict output probabilities
                preds = model.predict(padded_input, verbose=0)[0]
                
                # Retrieve top 3 candidates
                top_idx = np.argsort(preds)[::-1][:3]
                
                top_predictions = []
                for idx in top_idx:
                    word = tokenizer.index_word.get(int(idx), "???")
                    confidence = float(preds[idx])
                    top_predictions.append({
                        "word": word,
                        "confidence": round(confidence, 4)
                    })
                
                logger.info(f"Inference output for {model_name}: {top_predictions}")
                return top_predictions

            elif model_name == "DistilGPT2":
                tokenizer = UnifiedPredictionPipeline._transformer_tokenizer
                import torch

                # Tokenize inputs
                inputs = tokenizer(cleaned_prompt, return_tensors="pt")
                
                model.eval()
                with torch.no_grad():
                    outputs = model(**inputs)
                    
                    # Extract last token causal logit distribution
                    logits = outputs.logits[0, -1, :]
                    probs = torch.softmax(logits, dim=-1)
                    
                    # Retrieve top 3 tokens
                    top_probs, top_idx = torch.topk(probs, 3)
                    
                    top_predictions = []
                    for prob, idx in zip(top_probs, top_idx):
                        word = tokenizer.decode([idx.item()]).strip()
                        if not word:
                            word = "[punctuation]"
                        top_predictions.append({
                            "word": word,
                            "confidence": round(prob.item(), 4)
                        })
                
                logger.info(f"Inference output for DistilGPT2: {top_predictions}")
                return top_predictions

        except Exception as e:
            raise CustomException(e, sys)
