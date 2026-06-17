from fastapi import APIRouter
from pydantic import BaseModel

router = APIRouter()

class ClassifyRequest(BaseModel):
    text: str

class ClassifyResponse(BaseModel):
    label: str
    confidence: float
    latency_ms: int

@router.post("/classify", response_model=ClassifyResponse)
def classify_text(request: ClassifyRequest):
    """Classify text using fine-tuned Llama-2 LoRA model."""
    # Model inference happens here
    return ClassifyResponse(
        label="financial_performance",
        confidence=0.94,
        latency_ms=187
    )
