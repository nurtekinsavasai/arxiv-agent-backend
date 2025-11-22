import os
from typing import List

from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForCausalLM
from sentence_transformers import SentenceTransformer
import torch

app = FastAPI()

# --------- Model setup ---------

# Smaller open model for chat to reduce memory and CPU load
CHAT_MODEL_NAME = os.getenv("CHAT_MODEL_NAME", "microsoft/phi-2")

# Force CPU for stability on Mac
DEVICE = "cpu"

print(f"Loading chat model: {CHAT_MODEL_NAME} on {DEVICE}")
chat_tokenizer = AutoTokenizer.from_pretrained(CHAT_MODEL_NAME)
chat_model = AutoModelForCausalLM.from_pretrained(
    CHAT_MODEL_NAME,
    torch_dtype=torch.float32,
)
chat_model.to(DEVICE)
chat_model.eval()

# Embedding model
EMBED_MODEL_NAME = os.getenv("EMBED_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2")
print(f"Loading embedding model: {EMBED_MODEL_NAME}")
embed_model = SentenceTransformer(EMBED_MODEL_NAME)


# --------- Request / response schemas ---------

class ChatRequest(BaseModel):
    model: str
    prompt: str
    temperature: float = 0.2


class ChatResponse(BaseModel):
    content: str


class EmbeddingRequest(BaseModel):
    model: str
    texts: List[str]


class EmbeddingResponse(BaseModel):
    embeddings: List[List[float]]


# --------- Endpoints ---------

@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    """
    Simple completion endpoint.
    It ignores req.model and always uses CHAT_MODEL_NAME.
    """
    text = req.prompt

    inputs = chat_tokenizer(text, return_tensors="pt")
    input_ids = inputs["input_ids"].to(DEVICE)
    attention_mask = inputs.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask.to(DEVICE)

    with torch.no_grad():
        output_ids = chat_model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=200,        # shorter outputs for speed
            do_sample=False,           # greedy decoding, faster and deterministic
            temperature=req.temperature,
        )

    full_text = chat_tokenizer.decode(output_ids[0], skip_special_tokens=True)
    return ChatResponse(content=full_text)


@app.post("/embeddings", response_model=EmbeddingResponse)
def embeddings(req: EmbeddingRequest):
    """
    Embedding endpoint.
    It ignores req.model and always uses EMBED_MODEL_NAME.
    """
    if not req.texts:
        return EmbeddingResponse(embeddings=[])

    vectors = embed_model.encode(req.texts, convert_to_numpy=True)
    return EmbeddingResponse(embeddings=vectors.tolist())


@app.get("/health")
def health():
    return {"status": "ok"}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "server:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
    )
