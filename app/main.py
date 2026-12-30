import os
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from openai import OpenAI
from phoenix.otel import register

from app.schemas import QARequest, QAResponse

VLLM_BASE_URL = os.getenv("VLLM_BASE_URL", "http://localhost:8000/v1")
DEFAULT_MODEL = os.getenv("MODEL_NAME", "pubmedqa")
PHOENIX_ENDPOINT = os.getenv("PHOENIX_COLLECTOR_ENDPOINT", "http://localhost:6006/v1/traces")
PHOENIX_PROJECT = os.getenv("PHOENIX_PROJECT_NAME", "pubmedqa-qlora-serving")

SYSTEM_PROMPT = (
    "You are a professional medical research assistant. "
    "Answer the question concisely using only the provided context."
)

tracer_provider = None
client: OpenAI | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global tracer_provider, client

    # Initialize Arize Phoenix tracing (exports spans over HTTP in background batches)
    tracer_provider = register(
        project_name=PHOENIX_PROJECT,
        endpoint=PHOENIX_ENDPOINT,
        protocol="http/protobuf",
        batch=True,
        auto_instrument=True,
    )

    # OpenAI-compatible client pointed at vLLM (api_key is required by SDK, unused by local vLLM)
    client = OpenAI(base_url=VLLM_BASE_URL, api_key=os.getenv("VLLM_API_KEY", "EMPTY"))
    yield

    # Flush queued trace spans cleanly on shutdown
    if tracer_provider is not None:
        tracer_provider.shutdown()


app = FastAPI(
    title="PubMedQA QLoRA Serving API",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "vllm_base_url": VLLM_BASE_URL,
        "default_model": DEFAULT_MODEL,
        "phoenix_project": PHOENIX_PROJECT,
    }


@app.post("/answer", response_model=QAResponse)
def answer_question(req: QARequest):
    if client is None:
        raise HTTPException(status_code=503, detail="LLM client not initialized")

    target_model = req.model or DEFAULT_MODEL
    joined_context = "\n".join(req.context)
    user_prompt = (
        f"Context:\n{joined_context}\n\n"
        f"Question: {req.question}\n\n"
        "Provide a concise evidence-based answer using only the context above."
    )

    start = time.perf_counter()
    try:
        resp = client.chat.completions.create(
            model=target_model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=req.max_tokens,
            temperature=req.temperature,
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"vLLM request failed: {exc}") from exc

    latency_ms = (time.perf_counter() - start) * 1000.0
    usage = resp.usage
    answer_text = (resp.choices[0].message.content or "").strip()

    return QAResponse(
        answer=answer_text,
        model=target_model,
        latency_ms=round(latency_ms, 2),
        prompt_tokens=usage.prompt_tokens if usage else 0,
        completion_tokens=usage.completion_tokens if usage else 0,
        total_tokens=usage.total_tokens if usage else 0,
    )
