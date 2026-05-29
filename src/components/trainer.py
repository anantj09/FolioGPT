import os
import sys
import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import Callback

from src.utils.common import read_yaml
from src.utils.logger import logger
from src.exception import CustomException

paths_config = read_yaml("configs/paths_config.yaml")
training_config = read_yaml("configs/training_config.yaml")

MODELS_DIR = paths_config["models_dir"]
BATCH_SIZE = training_config["batch_size"]
EPOCHS = training_config["epochs"]

class AccuracyConvergenceEarlyStopping(Callback):
    def __init__(self, patience=5, threshold=0.01):
        super(AccuracyConvergenceEarlyStopping, self).__init__()
        self.patience = patience
        self.threshold = threshold
        self.accuracy_history = []

    def on_epoch_end(self, epoch, logs=None):
        # Support both standard accuracy and sparse accuracy dynamically
        acc = logs.get('accuracy')
        if acc is None:
            acc = logs.get('sparse_categorical_accuracy')
            
        if acc is None:
            return
            
        self.accuracy_history.append(acc)
        
        # Check convergence over last N epochs
        if len(self.accuracy_history) >= self.patience:
            recent_accuracies = self.accuracy_history[-self.patience:]
            max_diff = np.max(recent_accuracies) - np.min(recent_accuracies)
            
            # If accuracy changes within a very narrow margin (e.g. <= 0.01) for 5 epochs, terminate
            if max_diff <= self.threshold:
                self.model.stop_training = True
                logger.info(
                    f"[CustomCallback] Training early stopped. Accuracy fluctuated within "
                    f"a narrow margin of {max_diff:.4f} (threshold: {self.threshold}) over the last {self.patience} epochs."
                )
                print(
                    f"\n[CyberNet Callback] Accuracy stabilized (diff: {max_diff:.4f} <= {self.threshold}) "
                    f"for {self.patience} epochs. Terminating training to prevent overfitting."
                )

class ModelTrainer:
    def __init__(self, model, model_name):
        self.model = model
        self.model_name = model_name
        os.makedirs(MODELS_DIR, exist_ok=True)
        self.model_save_path = os.path.join(MODELS_DIR, f"{model_name}.keras")
        
        self.patience = training_config["early_stopping"]["patience"]
        self.threshold = training_config["early_stopping"]["threshold"]

    def train(self, X_train, y_train, X_val=None, y_val=None):
        try:
            logger.info(f"Starting training for Keras model: {self.model_name}")
            print(f"Training model: {self.model_name}...")
            
            # Register our custom accuracy early stopping callback
            custom_early_stop = AccuracyConvergenceEarlyStopping(
                patience=self.patience,
                threshold=self.threshold
            )
            
            validation_data = None
            if X_val is not None and y_val is not None:
                validation_data = (X_val, y_val)
                
            history = self.model.fit(
                X_train,
                y_train,
                epochs=EPOCHS,
                batch_size=BATCH_SIZE,
                validation_data=validation_data,
                callbacks=[custom_early_stop],
                verbose=1
            )
            
            # Save the trained Keras model
            logger.info(f"Saving trained {self.model_name} model to {self.model_save_path}")
            self.model.save(self.model_save_path)
            
            print(f"{self.model_name} trained successfully and saved.")
            return history

        except Exception as e:
            raise CustomException(e, sys)
