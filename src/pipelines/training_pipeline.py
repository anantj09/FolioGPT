import os
import sys
import pandas as pd

from src.components.data_collection import DataCollection
from src.components.preprocessing import DataPreprocessing
from src.components.trainer import ModelTrainer
from src.components.evaluator import ModelEvaluator

from src.models.lstm_model import LSTMModel
from src.models.gru_model import GRUModel
from src.models.cnn_model import CNNModel
from src.models.transformer_model import TransformerModelTuner

from src.utils.logger import logger
from src.utils.visualization import VisualizationManager
from src.exception import CustomException

class TrainingPipeline:
    def __init__(self):
        self.collector = DataCollection()
        self.preprocessor = DataPreprocessing()
        self.evaluator = ModelEvaluator()
        self.visualizer = VisualizationManager()

    def run_pipeline(self):
        try:
            logger.info("Modular Training Pipeline started")
            print("==================================================")
            print("🚀 FolioGPT: Starting Shakespeare Next-Word Predictor Pipeline")
            print("==================================================")

            # Step 1: Collect raw text
            raw_text_path = self.collector.collect_data()

            # Step 2: Preprocess dataset for Keras RNN/CNN models
            X_train, X_test, y_train, y_test, total_words, max_sequence_len = (
                self.preprocessor.preprocess_dataset()
            )

            # Define Keras models
            keras_models = {
                "LSTM": LSTMModel(),
                "GRU": GRUModel(),
                "CNN": CNNModel()
            }

            results = []

            # Step 3: Train and evaluate each Keras model
            for model_name, model_builder in keras_models.items():
                logger.info(f"Pipeline: Training {model_name}")
                print(f"\n--- Fitting Neural Net: {model_name} ---")
                
                model = model_builder.build_model(total_words, max_sequence_len)
                trainer = ModelTrainer(model=model, model_name=model_name)
                
                # Fit model (validates against X_test/y_test splits)
                history = trainer.train(X_train, y_train, X_test, y_test)
                
                # Plot learning curves
                self.visualizer.plot_training_history(history.history, model_name)
                
                # Evaluate and collect test metrics
                metrics = self.evaluator.evaluate_keras_model(model, X_test, y_test)
                metrics["model"] = model_name
                results.append(metrics)

            # Step 4: Fine-tune DistilGPT2 Causal Transformer
            print("\n--- Transfer Learning: Fine-tuning DistilGPT2 ---")
            tuner = TransformerModelTuner()
            transformer_dir = tuner.fine_tune_model(raw_text_path)

            # Evaluate DistilGPT2 causal accuracy/loss
            transformer_metrics = self.evaluator.evaluate_transformer_model(
                transformer_dir,
                raw_text_path
            )
            transformer_metrics["model"] = "DistilGPT2"
            results.append(transformer_metrics)

            # Step 5: Save benchmarks comparison
            os.makedirs("experiments", exist_ok=True)
            results_df = pd.DataFrame(results)
            results_df.to_csv("experiments/model_comparison.csv", index=False)
            
            # Generate benchmarks bar chart
            self.visualizer.plot_model_comparison(results_df)

            print("\n==================================================")
            print("🎉 FolioGPT Pipeline completed successfully!")
            print(f"Metrics saved to experiments/model_comparison.csv")
            print("Visualizations generated under artifacts/plots/")
            print("==================================================")
            logger.info("Modular Training Pipeline completed successfully")
            
            return results_df

        except Exception as e:
            raise CustomException(e, sys)

if __name__ == "__main__":
    pipeline = TrainingPipeline()
    pipeline.run_pipeline()
