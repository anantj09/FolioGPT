# FolioGPT: The Shakespearean Next-Word Predictor

![Python](https://img.shields.io/badge/Python-3.10-blue)
![Framework](https://img.shields.io/badge/Framework-Keras_%7C_PyTorch-darkgreen)
![Flask](https://img.shields.io/badge/Flask-WebApp-black)
![Deployment](https://img.shields.io/badge/Deployment-HuggingFace_Spaces-orange)
![License](https://img.shields.io/badge/License-MIT-c5a059)

**FolioGPT** is a production-grade, end-to-end Machine Learning pipeline and interactive playground. It benchmarks classical sequence networks against state-of-the-art causal transformers, trained directly on the literary voice of William Shakespeare (1623).

The entire system operates as a unified, config-driven pipeline combining:
* **Multi-Model Benchmarking**: Benchmarking Keras sequential architectures (LSTM, GRU, 1D CNN) against fine-tuned PyTorch causal transformers (`distilgpt2`).
* **Elizabethan Syntactic Modeling**: Fitted over Andréj Karpathy's Tiny Shakespeare corpus (~202,000 words) using sparse integer mapping to bypass local memory OOM exceptions.
* **Deep Regularization**: Restricting raw memorization using 0.4 dropout gates and L2 kernel constraints to produce robust, generalized text generation.
* **1623 First Folio Workspace**: An immersive, parchment-and-ink interactive Flask dashboard with brass astrolabe latency gauges, top candidate completion lists, and dynamic co-processing NLP insights.

**Live App:** [Access FolioGPT on Hugging Face Spaces](https://huggingface.co/spaces/anantj09/FolioGPT)

---

## 🏗️ Project Architecture

Below is the complete architectural layout of the **FolioGPT** platform, mapping everything from crawled Gutenberg mirrors to browser autocomplete completion rendering:

![FolioGPT System Architecture](assets/architecture/system_architecture.png)

---

## 🖥️ UI Screenshots

<p align="center">
  <img src="assets/screenshots/ui_mainpage_screenshot.png" width="48%" alt="FolioGPT Homepage">
  <img src="assets/screenshots/ui_dashboard_screenshot.png" width="48%" alt="FolioGPT Dashboard">
</p>

---

## 📂 Project Directory Structure

```bash
micro_NextWordPredict/
│
├── artifacts/
│   ├── architecture/        # System design diagram
│   ├── distilgpt2_model/    # Fine-tuned PyTorch Transformer checkpoints
│   ├── models/              # Stacked LSTM, GRU, CNN Keras checkpoints
│   └── plots/               # High-fidelity parchment-themed history curves
│
├── configs/                 # YAML-driven settings
│   ├── model_config.yaml    # Hidden layer sizes and regularizations
│   ├── paths_config.yaml    # Output directories mapping
│   └── training_config.yaml # Epochs, batch sizes, and criteria
│
├── data/                    # Shakespeare textual datasets
│   └── hamlet.txt           # Active Tiny Shakespeare text corpus
│
├── experiments/             # Tabular comparison records
│   └── model_comparison.csv # Performance benchmarks of trained architectures
│
├── notebooks/               # Research prototypes
│
├── src/                     # Modular NLP pipelines
│   ├── components/          # Ingestion, preprocessing, evaluation
│   ├── models/              # Deep regularized architecture scripts
│   ├── pipelines/           # Modular Training and Unified Prediction gates
│   └── utils/               # Custom visualizations & logging
│
├── static/                  # Antique ledger styling css & js
│   ├── css/                 # Parchment and burgundy responsive grids
│   └── js/                  # Real-time autocomplete completor script
│
├── templates/               # HTML interfaces
│   ├── index.html           # Gateway landing page
│   └── dashboard.html       # Causal predictor terminal page
│
├── app.py                   # Flask server entrypoint
├── Dockerfile               # Hugging Face deployment container
├── requirements.txt         # Package dependencies
└── README.md
```

---

## 🎨 Performance Benchmarks (Parchment Styled)

Our evaluation engine compares models on unseen validation splits across both **Top-1** (exact word match) and **Top-5** (correct word in top 5 suggestions) causal metrics:

![FolioGPT Performance Benchmark](assets/plots/model_comparison.png)

*The above chart is automatically rendered in the project's signature parchment-and-ink design for seamless repository presentation.*

> [!NOTE]
> ### 🧠 Understanding Causal Accuracy & "Low" Top-1 Metrics
> Next-word prediction (causal language modeling) is inherently a high-entropy task. Unlike classification models selecting among a few set classes, sequential models must select a single correct token out of a massive **12,632-word vocabulary** (or **50,257** for DistilGPT2).
>
> In many contexts (e.g., *"To be or not to..."*), a wide variety of words are grammatically and semantically correct (*be*, *die*, *speak*, *sleep*), making a **Top-1 exact match** an exceptionally strict threshold. Compounding this is the complexity of Elizabethan English, which features archaic grammar, inversions, and poetic phrasing. Furthermore, to prevent sequential networks from simply memorizing the dataset (which results in overfitted, highly repetitive generation), we enforced deep regularization (0.4 dropout + L2 kernel bounds).
>
> This is why **Top-5 Causal Accuracy** is the industry standard for text generation. When measuring if the correct word is in the model's top 5 predictions, Keras recurrent architectures scale to **~20% - 24%** and DistilGPT2 reaches **~60.3%**, showing strong probability-distribution alignment.

---

## 📊 Corpus Statistics & Memory Optimizations

### The Goldilocks Corpus: Tiny Shakespeare
* **Total Word Tokens**: **202,651** words
* **Unique Vocabulary (Raw lower)**: **23,641** words
* **Keras-Tokenized Vocabulary**: **12,632** words (punctuation-stripped)
* **Plays Included**: Large contiguous selections from *Coriolanus, Julius Caesar, The Tempest, Measure for Measure, King Richard III, Romeo and Juliet, Henry VI (Parts 1-3), As You Like It*, and *Hamlet*.

### Why not the Complete Works (880k+ words)?
A full 880,000+ words corpus yields a vocabulary size of over **31,500+ unique words**. Vectorizing this scale on local hardware or standard virtual environments (like WSL) creates severe bottlenecking:
1. **OOM Crashes**: Traditional one-hot target encoding builds dense target arrays of shape `(N_samples, 31500)`. This balloons memory requirements beyond **40 GB+ of RAM**, immediately triggering operating system OOM Killers.
2. **The FolioGPT Fix**: We bypassed dense categorical arrays by keeping target values in a **1D sparse integer array** (saving ~10GB of RAM) and compiling networks with `sparse_categorical_crossentropy` and `SparseTopKCategoricalAccuracy(k=5)`.
3. **Optimal Convergence**: The 202k-word Tiny Shakespeare corpus preserves rich 17th-century syntactic structures while letting sequential models train to convergence in under 10 minutes.

---

## ⚙️ Config-Driven Architecture

The entire project operates off modular, easily adjustable configurations written in YAML.

### Training Configuration (`configs/training_config.yaml`):
```yaml
epochs: 15
batch_size: 128
learning_rate: 0.001
early_stopping_patience: 3
```

### Model Layer Dimensions (`configs/model_config.yaml`):
```yaml
embedding_dim: 128
lstm_units: 150
gru_units: 150
conv_filters: 128
conv_kernel_size: 3
dropout_rate: 0.4
l2_reg: 0.0001
```

### Path Directives (`configs/paths_config.yaml`):
```yaml
data_dir: data/
artifacts_dir: artifacts/
models_dir: artifacts/models/
plots_dir: artifacts/plots/
```

---

## 💻 Running the Project (WSL/Linux CLI)

### 1. Installation
Clone the repository and install requirements in your environment:
```bash
pip install -r requirements.txt
pip install -e .
```

### 2. Ingest the Data
Download the curated Shakespearean corpus:
```bash
python src/components/data_collection.py
```

### 3. Run the Modular ML Pipeline
Train all Keras baseline networks, fine-tune the causal DistilGPT2 transformer, evaluate metrics, and automatically generate comparison plots:
```bash
python -m src.pipelines.training_pipeline
```
* **Outputs**:
  - `artifacts/models/`: Saved `.keras` weights for LSTM, GRU, and CNN.
  - `artifacts/distilgpt2_model/`: Local HuggingFace weights and tokenizer config.
  - `artifacts/plots/`: High-fidelity parchment-themed training logs and comparison bar charts.
  - `experiments/model_comparison.csv`: Tabular logs of trained model scores.

### 4. Boot the Interactive Web Interface
Launch the Flask gateway server on port `7860`:
```bash
python app.py
```
Open **`http://127.0.0.1:7860`** in your browser to experience the First Folio interactive workspace!

---

# 🐳 Docker Support

Build Docker Image:
```bash
docker build -t foliogpt .
```

Run Container:
```bash
docker run -p 7860:7860 foliogpt
```

---

## 🧩 Technical Stack

* **Backend Gateway**: Python, Flask, Gunicorn
* **Deep Learning Frameworks**: TensorFlow 2.x, PyTorch
* **Transformers Architecture**: Hugging Face Transformers API (`distilgpt2` causal tokenizer and language model)
* **Visualization Utilities**: Matplotlib, Seaborn (overhauled in full-parchment styling)
* **Language Predictors**: Double-Layered LSTM, Stacked GRU, 1D Dilated Causal CNN

---

## 🔮 Future Roadmap

* **Creativity Sliders**: Integrate temperature, Top-K, and Top-P sampling controls directly onto the frontend parchment dashboard, allowing custom variations in vocabulary prediction.
* **Self-Attention Vector Visualizations**: Implement interactive attention-map graphs showing which previous word sequences DistilGPT2 is giving weight to in real-time.
* **Early Modern English Translation**: Incorporate a seq2seq helper model to translate modern-day colloquial text into elegant 17th-century Shakespearean blank verse.

---

## 👨‍💻 Credits & Socials

* **Developer**: [Anant Jain](https://github.com/anantj09)
* **Acknowledgements**: Dedicated to the works of William Shakespeare, utilizing Andréj Karpathy's clean `tinyshakespeare` compilation as the gold-standard ML text baseline.
* **License**: MIT License - Created for educational, research, and portfolio purposes.
