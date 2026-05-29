import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, Conv1D, Flatten, Dense, Dropout
from tensorflow.keras import regularizers

from src.utils.common import read_yaml
from src.utils.logger import logger

model_config = read_yaml("configs/model_config.yaml")
training_config = read_yaml("configs/training_config.yaml")

class CNNModel:
    def __init__(self):
        self.embedding_dim = model_config["embedding_dim"]
        self.filters = model_config["cnn_text"]["filters"]
        self.kernel_size = model_config["cnn_text"]["kernel_size"]
        self.dropout = 0.4
        
        self.optimizer = training_config["optimizer"]
        self.loss = training_config["loss"] # reads "sparse_categorical_crossentropy"

    def build_model(self, total_words, max_sequence_len):
        logger.info(f"Building Regularized 1D Causal CNN Model (Vocabulary: {total_words})")
        
        model = Sequential([
            Embedding(
                input_dim=total_words,
                output_dim=self.embedding_dim,
                input_length=max_sequence_len - 1
            ),
            Conv1D(
                filters=self.filters,
                kernel_size=self.kernel_size,
                padding='causal',
                activation='relu',
                kernel_regularizer=regularizers.l2(1e-4)
            ),
            Dropout(self.dropout),
            Conv1D(
                filters=64,
                kernel_size=self.kernel_size,
                padding='causal',
                activation='relu',
                kernel_regularizer=regularizers.l2(1e-4)
            ),
            Dropout(self.dropout),
            Flatten(),
            Dense(
                total_words, 
                activation='softmax',
                kernel_regularizer=regularizers.l2(1e-4)
            )
        ])

        # Sparse accuracy metrics
        metrics = [
            'sparse_categorical_accuracy',
            tf.keras.metrics.SparseTopKCategoricalAccuracy(k=5, name='top_5_accuracy')
        ]

        model.compile(
            loss=self.loss,
            optimizer=self.optimizer,
            metrics=metrics
        )
        
        logger.info("1D Causal CNN model successfully compiled with Sparse Top-5 metrics.")
        return model
