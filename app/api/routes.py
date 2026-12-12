"""HTTP routes: /generate, /generate/stream, /health, /metrics, and /.

Routes resolve the GenerationService from ``app.state`` (wired up by
the composition root in app.main) and delegate everything to it.
Domain errors are translated to clean JSON error bodies by the
exception handlers in app.main — no tracebacks ever leak to clients.
"""

from __future__ import annotations

import json
import time
import uuid

from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse
from prometheus_client import generate_latest
from starlette.responses import PlainTextResponse

from app.api.schemas import (
    ChatCompletionRequest,
    GenerateRequest,
    GenerateResponse,
    HealthResponse,
)
from app.core.errors import ModelNotLoadedError
from app.services.generation import GenerationService

router = APIRouter()


def _service(request: Request) -> GenerationService:
    return request.app.state.generation_service


@router.get("/", response_model=dict)
def root(request: Request) -> dict:
    service = _service(request)
    return {
        "service": "llm-serving-vllm",
        "model": service.engine.model_name,
        "model_loaded": service.engine.loaded,
        "endpoints": ["/health", "/generate", "/generate/stream", "/metrics"],
    }


@router.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    return _service(request).health()


@router.post("/generate", response_model=GenerateResponse)
def generate(request: Request, body: GenerateRequest) -> GenerateResponse:
    return _service(request).generate(body)


@router.get("/metrics")
def metrics() -> PlainTextResponse:
    return PlainTextResponse(generate_latest(), media_type="text/plain")


@router.post("/generate/stream")
async def generate_stream(request: Request, body: GenerateRequest) -> StreamingResponse:
    """Stream a completion as Server-Sent Events.

    Each event is ``data: {"text": "<delta>"}``; the stream ends with
    ``data: [DONE]``. Errors before the first token surface as the
    usual JSON error body; mid-stream errors arrive as an SSE error
    event.
    """
    service = _service(request)
    if not service.engine.loaded:
        raise ModelNotLoadedError("Model is not loaded.")

    async def events():
        try:
            async for chunk in service.stream(body):
                if chunk.text:
                    yield f"data: {json.dumps({'text': chunk.text})}\n\n"
        except Exception as exc:  # mid-stream: headers already sent
            yield f"data: {json.dumps({'error': str(exc)})}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(events(), media_type="text/event-stream")


def _chat_prompt(body: ChatCompletionRequest) -> str:
    """Flatten chat messages into a plain prompt.

    No chat template is applied: this service wraps a raw completion
    engine, so messages are rendered as ``role: content`` lines. Use a
    base/instruct model accordingly.
    """
    return "\n".join(f"{m.role}: {m.content}" for m in body.messages) + "\nassistant:"


@router.get("/v1/models")
def list_models(request: Request) -> dict:
    service = _service(request)
    return {
        "object": "list",
        "data": [
            {
                "id": service.engine.model_name,
                "object": "model",
                "owned_by": "llm-serving-vllm",
            }
        ],
    }


@router.post("/v1/chat/completions")
async def chat_completions(request: Request, body: ChatCompletionRequest):
    """OpenAI-compatible chat completions, streaming or not."""
    service = _service(request)
    gen = GenerateRequest(
        prompt=_chat_prompt(body),
        max_tokens=body.max_tokens,
        temperature=body.temperature,
        top_p=body.top_p,
    )
    completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
    created = int(time.time())
    model = service.engine.model_name

    if not body.stream:
        result = service.generate(gen)
        return {
            "id": completion_id,
            "object": "chat.completion",
            "created": created,
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": result.text},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": result.prompt_tokens,
                "completion_tokens": result.generated_tokens,
                "total_tokens": result.prompt_tokens + result.generated_tokens,
            },
        }

    if not service.engine.loaded:
        raise ModelNotLoadedError("Model is not loaded.")

    async def chunks():
        async for chunk in service.stream(gen):
            if not chunk.text:
                continue
            payload = {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [
                    {"index": 0, "delta": {"content": chunk.text}, "finish_reason": None}
                ],
            }
            yield f"data: {json.dumps(payload)}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(chunks(), media_type="text/event-stream")
