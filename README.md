# Research Agent - Backend Server

This repository contains the backend server for **Research Agent**, providing a free, open weight LLM and embedding service that the frontend Streamlit application can use instead of OpenAI APIs.

When the user selects **"Free hosted model"** in the Research Agent UI, the frontend sends HTTP requests to this backend to:

- compute text **embeddings** for semantic similarity, and  
- run a small **chat model** for short reasoning and prediction prompts.

The server is built with **FastAPI + Uvicorn** and uses **Hugging Face** models.

---

## 📂 Repository structure

```text
arxiv_agent_backend/
├── server.py          # Main FastAPI app: loads models and exposes HTTP endpoints
├── requirements.txt   # Python dependencies
├── .gitignore         # Ignore virtualenv, caches, model weights, etc.
├── LICENSE            # MIT license
└── README.md          # This file
```

### Files

**server.py**

- Loads the chat model and embedding model
- Defines request and response schemas with Pydantic
- Exposes:
  - `POST /chat`
  - `POST /embeddings`
  - `GET /health`
- Starts Uvicorn if run as a script

**requirements.txt**

Lists the Python packages required to run this server.

**.gitignore**

Ensures that `.venv/`, cache directories, model weights, and OS clutter are not committed.

**LICENSE**

MIT license.

## 🤖 Models used

The models are defined at the top of `server.py`.

### 1. Chat model

```python
CHAT_MODEL_NAME = os.getenv("CHAT_MODEL_NAME", "microsoft/phi-2")
```

By default this uses `microsoft/phi-2`:

- Small enough to run on CPU
- Reasonable for short completions and simple reasoning

Loaded with:

```python
chat_tokenizer = AutoTokenizer.from_pretrained(CHAT_MODEL_NAME)
chat_model = AutoModelForCausalLM.from_pretrained(
    CHAT_MODEL_NAME,
    torch_dtype=torch.float32,
)
chat_model.to("cpu")
chat_model.eval()
```

You can override the chat model by setting an environment variable before starting the server:

```bash
export CHAT_MODEL_NAME="microsoft/phi-2"   # or another compatible causal LM
```

### 2. Embedding model

```python
EMBED_MODEL_NAME = os.getenv("EMBED_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2")
embed_model = SentenceTransformer(EMBED_MODEL_NAME)
```

By default this uses `sentence-transformers/all-MiniLM-L6-v2`:

- 384 dimensional embeddings
- Fast on CPU
- Good semantic similarity performance

You can override the embedding model with:

```bash
export EMBED_MODEL_NAME="sentence-transformers/all-MiniLM-L6-v2"  # or another SentenceTransformer
```

## ▶️ Running the backend locally

From the backend folder:

```bash
cd ~/Projects/arxiv_agent_backend
```

### 1. Create and activate a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Start the server

```bash
python server.py
```

You should see something like:

```text
Loading chat model: microsoft/phi-2 on cpu
Loading embedding model: sentence-transformers/all-MiniLM-L6-v2
INFO:     Uvicorn running on http://0.0.0.0:8000 (Press CTRL+C to quit)
```

The backend is now listening on port 8000.

## 🔌 API endpoints

All endpoints are defined in `server.py`.

### 1. Health check

```
GET /health
```

**Response:**

```json
{
  "status": "ok"
}
```

### 2. Chat

**Endpoint:**

```
POST /chat
Content-Type: application/json
```

**Request body** (Pydantic model `ChatRequest`):

```json
{
  "model": "ignored-by-backend",
  "prompt": "Explain this paper in simple terms.",
  "temperature": 0.2
}
```

**Notes:**

- The `model` field is required by the schema but is ignored by the backend.
- The backend always uses the model defined in `CHAT_MODEL_NAME`.
- `temperature` is passed through to `generate`, but sampling is off (`do_sample=False`), so temperature has little effect with the current settings.

**Response** (Pydantic model `ChatResponse`):

```json
{
  "content": "Full decoded text from the model..."
}
```

The server uses greedy decoding with:

```python
chat_model.generate(
    input_ids=...,
    attention_mask=...,
    max_new_tokens=200,
    do_sample=False,
    temperature=req.temperature,
)
```

### 3. Embeddings

**Endpoint:**

```
POST /embeddings
Content-Type: application/json
```

**Request body** (Pydantic model `EmbeddingRequest`):

```json
{
  "model": "ignored-by-backend",
  "texts": [
    "first text to embed",
    "second text to embed"
  ]
}
```

**Notes:**

- The `model` field is required by the schema but is ignored by the backend.
- The backend always uses the model defined in `EMBED_MODEL_NAME`.

**Response** (Pydantic model `EmbeddingResponse`):

```json
{
  "embeddings": [
    [0.0123, -0.0456, ...],
    [0.0007,  0.0890, ...]
  ]
}
```

Each inner list is a float vector produced by `SentenceTransformer.encode`.

## 🔗 How the frontend uses this backend

In the Research Agent Streamlit app (separate repository):

- If the user selects **OpenAI**, no calls are made to this backend.
- If the user selects **Free hosted model**, the frontend sends:
  - `POST /embeddings` for semantic similarity filtering
  - `POST /chat` for optional reasoning and predictions

The frontend builds the JSON payloads in the expected shape and points to:

```text
http://localhost:8000
```

when running locally.

If you deploy this backend to a remote server, you can change the base URL in the frontend to use that server instead.

## 🌐 Deploying the backend (optional)

You can deploy this backend to any environment that supports Python, for example:

- Fly.io
- DigitalOcean Droplets
- Render
- AWS EC2

Typical steps:

1. Create a small VM or container.
2. Install Python and git.
3. Clone this repository.
4. Create a virtual environment and install `requirements.txt`.
5. Run `python server.py` behind a process manager (for example systemd).
6. Expose port 8000 through a reverse proxy (for example Nginx) if needed.

## 📄 License

This project is licensed under the MIT License. See LICENSE for details.
