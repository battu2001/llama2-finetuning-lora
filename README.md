# Llama-2 Fine-Tuning Pipeline with LoRA and Semantic Search

A scalable, cost-efficient LLM fine-tuning pipeline for domain-specific classification using Llama-2, LoRA (Low-Rank Adaptation), HuggingFace Transformers, Pinecone vector database, FastAPI, Docker, Kafka, and Memcached. Reduces training cost by 55% vs full fine-tuning while maintaining model performance.

---

## Overview

This project implements a full end-to-end pipeline for:
1. **Fine-tuning Llama-2** on domain-specific classification tasks using LoRA adapters
2. **Semantic search** over enterprise knowledge bases using Pinecone vector database
3. **Serving** the fine-tuned model via a containerized FastAPI service with Kafka-driven async messaging and Memcached caching

---

## Architecture

```
Training Pipeline                    Inference Pipeline
─────────────────                    ──────────────────
Raw Domain Data                      Client Request
      │                                    │
      ▼                                    ▼
Data Preprocessing                   FastAPI Service (Docker)
      │                                    │
      ▼                              ┌─────┴──────┐
HuggingFace Datasets                 │            │
      │                          Memcached    Kafka Topic
      ▼                          (cache hit)  (async queue)
Llama-2 Base Model                   │            │
      │                              ▼            ▼
LoRA Adapter Injection          Pinecone      LoRA Fine-tuned
(rank=16, alpha=32)             Similarity    Llama-2 Model
      │                         Search              │
      ▼                              │              │
Fine-tuned Model                     └──────┬───────┘
      │                                     │
      ▼                               Response Generation
Model Artifacts (S3)                        │
                                            ▼
                                      Client Response
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| Base Model | Llama-2-7B (Meta) |
| Fine-tuning | LoRA via PEFT (HuggingFace) |
| Training Framework | HuggingFace Transformers, Accelerate |
| Vector Database | Pinecone |
| API Framework | FastAPI |
| Async Messaging | Kafka |
| Caching | Memcached |
| Containerization | Docker |
| Language | Python 3.11 |
| Testing | pytest |

---

## Key Results

| Metric | Full Fine-Tuning | LoRA (This Project) |
|---|---|---|
| Training cost | Baseline | **55% reduction** |
| Trainable parameters | 100% (~7B) | ~0.1% (~8M) |
| Classification accuracy | 91.2% | 90.8% |
| Training time | ~18 hrs (A100) | ~6 hrs (A100) |
| Model storage | ~28GB | ~35MB (adapter only) |

---

## Project Structure

```
llama2-finetuning-lora/
├── training/
│   ├── dataset_prep.py            # Data loading and preprocessing
│   ├── train.py                   # LoRA fine-tuning script
│   ├── evaluate.py                # Model evaluation
│   └── config/
│       └── lora_config.yaml       # LoRA hyperparameters
├── inference/
│   ├── app/
│   │   ├── main.py                # FastAPI application
│   │   ├── routes/
│   │   │   ├── classify.py        # Classification endpoint
│   │   │   └── search.py          # Semantic search endpoint
│   │   └── services/
│   │       ├── model_service.py   # LoRA model loading + inference
│   │       ├── pinecone_service.py # Vector search
│   │       ├── kafka_consumer.py  # Async request processing
│   │       └── cache.py           # Memcached integration
├── tests/
│   ├── unit/
│   │   ├── test_model_service.py
│   │   └── test_pinecone_service.py
│   └── integration/
│       └── test_api_endpoints.py
├── docker/
│   ├── Dockerfile
│   └── docker-compose.yml
├── requirements.txt
└── README.md
```

---

## Setup & Installation

### Prerequisites

- Python 3.11+
- Docker & Docker Compose
- CUDA-compatible GPU (for training; inference runs on CPU/GPU)
- HuggingFace account + access to `meta-llama/Llama-2-7b-hf`
- Pinecone API key
- Kafka broker (local or cloud)

### 1. Clone the repository

```bash
git clone https://github.com/battu2001/llama2-finetuning-lora.git
cd llama2-finetuning-lora
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Set environment variables

```bash
cp .env.example .env
```

Edit `.env`:

```env
HUGGINGFACE_TOKEN=your_hf_token
PINECONE_API_KEY=your_pinecone_api_key
PINECONE_ENV=us-east-1-aws
PINECONE_INDEX_NAME=enterprise-knowledge
KAFKA_BOOTSTRAP_SERVERS=localhost:9092
MEMCACHED_HOST=localhost
MEMCACHED_PORT=11211
MODEL_PATH=./artifacts/llama2-lora-adapter
```

### 4. Fine-tune the model

```bash
python training/train.py --config training/config/lora_config.yaml
```

LoRA config (`lora_config.yaml`):

```yaml
model_name: meta-llama/Llama-2-7b-hf
lora_r: 16
lora_alpha: 32
lora_dropout: 0.05
target_modules: ["q_proj", "v_proj"]
num_train_epochs: 3
per_device_train_batch_size: 4
learning_rate: 2e-4
fp16: true
output_dir: ./artifacts/llama2-lora-adapter
```

### 5. Start inference services with Docker Compose

```bash
docker-compose up -d
```

### 6. Run tests

```bash
pytest tests/ -v
```

### 7. Access the API

```
http://localhost:8000/docs
```

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| POST | `/api/v1/classify` | Domain-specific text classification |
| POST | `/api/v1/search` | Semantic search over knowledge base |
| POST | `/api/v1/index` | Index new documents into Pinecone |
| GET | `/api/v1/health` | Health check |

### Example — Classify text

```bash
curl -X POST http://localhost:8000/api/v1/classify \
  -H "Content-Type: application/json" \
  -d '{"text": "The quarterly earnings exceeded analyst expectations by 12%"}'
```

**Response:**

```json
{
  "label": "financial_performance",
  "confidence": 0.94,
  "latency_ms": 187
}
```

### Example — Semantic search

```bash
curl -X POST http://localhost:8000/api/v1/search \
  -H "Content-Type: application/json" \
  -d '{
    "query": "risk management strategies for volatile markets",
    "top_k": 5
  }'
```

**Response:**

```json
{
  "results": [
    {
      "id": "doc_789",
      "text": "Hedging strategies during market volatility...",
      "score": 0.91
    }
  ],
  "latency_ms": 43,
  "cache_hit": true
}
```

---

## LoRA — How It Works

LoRA (Low-Rank Adaptation) freezes the original model weights and injects small trainable rank decomposition matrices into the attention layers:

```
Standard: h = W₀x
LoRA:      h = W₀x + BAx   (where B ∈ R^{d×r}, A ∈ R^{r×k}, rank r << d)
```

This means:
- Only **~8M parameters** are trained instead of 7B
- Adapter weights are **35MB** vs 28GB for the full model
- Multiple domain adapters can be **hot-swapped** at inference time
- Enables understanding of the difference between **fine-tuning, RAG, and prompt engineering** trade-offs

---

## Async Processing with Kafka

High-volume classification requests are processed asynchronously:

1. Client submits request → FastAPI pushes message to Kafka topic `classify-requests`
2. Kafka consumer picks up message → runs inference → pushes result to `classify-results`
3. Client polls `/api/v1/results/{job_id}` for completion
4. Memcached caches results for repeated queries (TTL: 1 hour)

---

## Key Engineering Decisions

- **LoRA over full fine-tuning** — 55% cost reduction with <0.5% accuracy drop; adapters are modular and swappable
- **Pinecone for vector search** — managed, high-availability vector DB with sub-50ms p99 latency at scale
- **Kafka for async inference** — decouples API from GPU-bound model inference, prevents timeout failures under load
- **Memcached for result caching** — repeated semantic search queries served in <5ms vs ~40ms uncached
- **Docker containerization** — reproducible environments, easy horizontal scaling

---

## License

MIT
