import os
import time
from flask import Flask, render_template, request, jsonify

from src.pipelines.unified_prediction_pipeline import UnifiedPredictionPipeline
from src.utils.logger import logger

app = Flask(__name__)

# Auto-download models if missing (for Hugging Face Spaces environment)
try:
    import download_models
    download_models.download_all_models()
except Exception as download_err:
    print(f"[*] Model download check completed/skipped: {str(download_err)}")

# Initialize pipeline (lazy-loads individual models on query)
pipeline = UnifiedPredictionPipeline()

def generate_causal_ai_insights(model_type, prompt, top_prediction):
    """
    Generates rich, high-fidelity cyberpunk co-processing insights based on 
    the selected deep learning sequence model.
    """
    insights = {
        "LSTM": (
            f"[FolioGPT - LSTM Core] Scanned sequence context. Stacked LSTM gates (Forget, "
            f"Input, Output) maintained long-term semantic dependencies. Predicted "
            f"token '{top_prediction}' using cell state weights."
        ),
        "GRU": (
            f"[FolioGPT - GRU Core] Sequential forward pass completed. Dual-gate GRU (Reset & Update) "
            f"efficiently mapped causal trajectory over the prompt. Token '{top_prediction}' resolved "
            f"with minimized memory bottleneck."
        ),
        "CNN": (
            f"[FolioGPT - Conv1D Core] Causal dilated receptive filters scanned temporal word tokens. "
            f"Strict causal padding blocked future token leaks, successfully mapping contiguous "
            f"Shakespearean phrase combinations to predict '{top_prediction}'."
        ),
        "DistilGPT2": (
            f"[FolioGPT - GPT2 Transformer] Multi-Head Causal Self-Attention resolved token-to-token "
            f"attention matrices over prompt context. Transfer-learned fine-tuned weights successfully "
            f"generated Shakespearean token '{top_prediction}'."
        )
    }
    return insights.get(model_type, "[FolioGPT] Matrix forward pass completed.")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/dashboard")
def dashboard():
    return render_template("dashboard.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        prompt = request.form.get("prompt", "").strip()
        model_type = request.form.get("model_type", "GRU")

        if not prompt:
            return jsonify({"error": "Prompt text cannot be empty."}), 400

        start_time = time.time()
        # Query unified prediction pipeline (returns top 3 candidates)
        predictions = pipeline.predict_next_words(prompt=prompt, model_name=model_type)
        end_time = time.time()
        
        inference_time = round(end_time - start_time, 4)

        top_word = predictions[0]["word"] if len(predictions) > 0 else "[none]"
        
        # Generate rich contextual architectural insights
        ai_insights = generate_causal_ai_insights(
            model_type=model_type,
            prompt=prompt,
            top_prediction=top_word
        )

        return jsonify({
            "prompt": prompt,
            "model_type": model_type,
            "predictions": predictions,
            "inference_time": inference_time,
            "ai_insights": ai_insights
        })

    except Exception as e:
        logger.error(f"Inference gateway error: {str(e)}")
        return jsonify({"error": "Forward pass compilation failed. Ensure pipeline is trained."}), 500

if __name__ == "__main__":
    # Hugging Face Spaces port is 7860
    app.run(host="0.0.0.0", port=7860, debug=False)
