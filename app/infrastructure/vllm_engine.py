"""vLLM model engine wrapper.

The vLLM import is intentionally lazy: importing this module must work
without vLLM installed, so the API surface can be tested on a CPU-only
machine with the light dependencies. The model is only loaded when
:meth:`ModelEngine.load` is called.

The engine speaks plain dataclasses, not API schemas — the service
layer owns the translation to HTTP request/response models.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass

from app.core.errors import GenerationError, ModelNotLoadedError
from app.core.logging import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class StreamChunk:
    """One streamed delta; token counts fill in on the final chunk."""

    text: str
    prompt_tokens: int = 0
    generated_tokens: int = 0
    finished: bool = False


@dataclass(frozen=True)
class GenerationResult:
    """Raw result of one engine generation."""

    text: str
    prompt_tokens: int
    generated_tokens: int
    latency_seconds: float


class ModelEngine:
    """Thin wrapper around a vLLM LLM instance."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self._llm = None
        self._sampling_params_cls = None
        self._async_engine = None
        self.loaded = False

    def load(self) -> None:
        """Load the model with vLLM's async engine.

        The async engine is what makes token streaming possible; the
        synchronous generate() below is a thin wrapper that collects a
        stream, so there is only ever one engine (and one copy of the
        model in GPU memory).
        """
        from vllm import SamplingParams  # noqa: PLC0415  (lazy import)
        from vllm.engine.arg_utils import AsyncEngineArgs

        try:
            from vllm.v1.engine.async_llm import AsyncLLM as _AsyncEngine
        except ImportError:  # vLLM < 0.8
            from vllm import AsyncLLMEngine as _AsyncEngine

        logger.info("loading model", extra={"model": self.model_name})
        self._sampling_params_cls = SamplingParams
        self._async_engine = _AsyncEngine.from_engine_args(
            AsyncEngineArgs(model=self.model_name)
        )
        self.loaded = True
        logger.info("model loaded", extra={"model": self.model_name})

    async def stream(
        self,
        prompt: str,
        max_tokens: int,
        temperature: float,
        top_p: float,
    ) -> AsyncIterator[StreamChunk]:
        """Yield generated text deltas as the engine produces them."""
        if not self.loaded or self._async_engine is None:
            raise ModelNotLoadedError(
                "Model is not loaded. Set LOAD_MODEL_ON_STARTUP=1 or call "
                "the engine's load() before generating."
            )
        sampling_params = self._sampling_params_cls(
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
        )
        seen = ""
        try:
            async for output in self._async_engine.generate(
                prompt, sampling_params, uuid.uuid4().hex
            ):
                text = output.outputs[0].text
                # Outputs are cumulative; yield only the new suffix.
                if text.startswith(seen):
                    delta, seen = text[len(seen):], text
                else:  # delta-mode engines already send suffixes
                    delta, seen = text, seen + text
                finished = bool(getattr(output, "finished", False))
                if delta or finished:
                    yield StreamChunk(
                        text=delta,
                        prompt_tokens=len(getattr(output, "prompt_token_ids", []) or []),
                        generated_tokens=len(output.outputs[0].token_ids),
                        finished=finished,
                    )
        except Exception as exc:
            raise GenerationError(f"Generation failed: {exc}") from exc

    def generate(
        self,
        prompt: str,
        max_tokens: int,
        temperature: float,
        top_p: float,
    ) -> GenerationResult:
        """Generate a completion by collecting a stream.

        Raises ModelNotLoadedError / GenerationError.
        """
        if not self.loaded:
            raise ModelNotLoadedError(
                "Model is not loaded. Set LOAD_MODEL_ON_STARTUP=1 or call "
                "the engine's load() before generating."
            )

        async def _collect() -> tuple[str, int, int]:
            parts, prompt_tokens, generated_tokens = [], 0, 0
            async for chunk in self.stream(prompt, max_tokens, temperature, top_p):
                parts.append(chunk.text)
                prompt_tokens = chunk.prompt_tokens or prompt_tokens
                generated_tokens = chunk.generated_tokens or generated_tokens
            return "".join(parts), prompt_tokens, generated_tokens

        start = time.monotonic()
        text, prompt_tokens, generated_tokens = asyncio.run(_collect())
        return GenerationResult(
            text=text,
            prompt_tokens=prompt_tokens,
            generated_tokens=generated_tokens,
            latency_seconds=round(time.monotonic() - start, 3),
        )
