from pydantic import BaseModel, Field


class QARequest(BaseModel):
    question: str = Field(..., description="Medical research question")
    context: list[str] = Field(..., min_length=1, description="List of abstract/context paragraphs")
    model: str | None = Field(default=None, description="Override model ID (e.g. 'pubmedqa' or base model)")
    max_tokens: int = Field(default=150, ge=16, le=512)
    temperature: float = Field(default=0.0, ge=0.0, le=1.0)


class QAResponse(BaseModel):
    answer: str
    model: str
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
