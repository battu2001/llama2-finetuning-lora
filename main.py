from fastapi import FastAPI
from inference.app.routes import classify, search, health

app = FastAPI(
    title="Llama-2 LoRA Inference Service",
    description="Domain-specific classification and semantic search using fine-tuned Llama-2",
    version="1.0.0"
)

app.include_router(health.router, prefix="/api/v1")
app.include_router(classify.router, prefix="/api/v1")
app.include_router(search.router, prefix="/api/v1")
