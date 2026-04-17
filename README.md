# LLM Practice API

A collection of practice scripts exploring various Large Language Model (LLM) tasks and transformer-based NLP techniques using the HuggingFace transformers library.

## Overview

This repository demonstrates hands-on examples of:
- **Text Summarization** – Fine-tuning T5 on the BillSum dataset
- **Text Generation** – GPT-2 based text generation with sampling
- **Embeddings** – BERT contextual token representations
- **NLP Pipelines** – Sentiment analysis and text generation via HuggingFace's high-level API
- **ML Fundamentals** – Train/test splitting and imbalanced dataset handling (SMOTE)

## Files

### Core LLM Scripts

| File | Purpose |
|------|---------|
| `summarization.py` | Fine-tune T5-small on BillSum dataset for abstractive text summarization |
| `gpt-api.py` | Generate text using GPT-2 with temperature, top-k, and nucleus sampling |
| `bert-api.py` | Extract contextual embeddings using BERT |
| `llm-playground.py` | Demonstrate HuggingFace pipelines (text generation, sentiment analysis) |
| `train-test-split.py` | ML fundamentals: data splitting, model training, evaluation, and SMOTE for imbalanced data |

### Models & Data

| Folder | Contents |
|--------|----------|
| `my_awesome_billsum_model/` | Fine-tuned T5 checkpoint for bill summarization |

## Getting Started

### Installation

```bash
pip install transformers datasets evaluate rouge_score torch scikit-learn imbalanced-learn
```

### Quick Examples

#### 1. Text Summarization

Run the full training pipeline on BillSum:

```bash
python summarization.py
```

This script:
- Loads California bill data from HuggingFace Datasets
- Tokenizes and preprocesses text with T5 prefix
- Trains T5-small for 4 epochs with ROUGE evaluation
- Saves the model and tokenizer to `my_awesome_billsum_model/`
- Demonstrates inference on a sample bill

#### 2. Text Generation with GPT-2

```bash
python gpt-api.py
```

Generates text continuations with configurable:
- `temperature` – Controls randomness (0.7 recommended)
- `top_p` – Nucleus sampling threshold (0.95)
- `top_k` – Top-k sampling (disabled by default)
- `max_length` – Maximum generation length

#### 3. BERT Embeddings

```bash
python bert-api.py
```

Extracts contextual embeddings from BERT:
- Tokenizes input text
- Runs through BERT-base-uncased
- Returns `last_hidden_state` (token embeddings)

#### 4. HuggingFace Pipelines

```bash
python llm-playground.py
```

Demonstrates high-level pipeline abstractions:
- **Text Generation** – Generates continuations from prompts
- **Sentiment Analysis** – Classifies text as positive/negative with confidence scores

#### 5. ML Fundamentals

```bash
python train-test-split.py
```

Shows:
- Creating synthetic classification datasets
- Train/test splitting with stratification
- Logistic Regression training and evaluation
- SMOTE for handling imbalanced data

## Key Concepts Covered

### Seq2Seq Models
- T5 architecture for conditional text generation
- Prefix tuning ("summarize: " prompt)
- ROUGE metric for summarization evaluation

### Language Models
- GPT-2 autoregressive text generation
- Sampling strategies (temperature, top-k, nucleus)
- Tokenization and decoding

### Embeddings
- BERT contextual representations
- Token-level embeddings vs. sentence embeddings

### Data & Training
- Dataset preprocessing and tokenization
- Imbalanced class handling with SMOTE
- Model evaluation and metrics

## Tech Stack

- **Python 3.7+**
- **HuggingFace Transformers** – Model loading and pipelines
- **Datasets** – Dataset utilities
- **PyTorch** – Backend for model inference
- **scikit-learn** – ML utilities and evaluation
- **imbalanced-learn** – SMOTE resampling
- **evaluate** – ROUGE score computation

## Notes

- Models are downloaded on first run and cached locally
- Fine-tuning scripts use smaller models (T5-small) for faster training
- GPU support via PyTorch (CPU fallback available but slower)
- All scripts are standalone and can be run individually

## References

- [HuggingFace Transformers](https://huggingface.co/docs/transformers/)
- [BillSum Dataset](https://huggingface.co/datasets/billsum)
- [T5 Paper](https://arxiv.org/abs/1910.10683)
- [BERT Paper](https://arxiv.org/abs/1810.04805)
