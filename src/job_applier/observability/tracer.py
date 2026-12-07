"""Per-node token, cost, and latency tracing utilities."""

from __future__ import annotations

import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

# Approximate USD per 1M tokens (input, output) for local cost telemetry.
_MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-3.8-flash": (0.15, 0.60),
    "gemini-2.5-pro": (1.25, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "claude-3-5-haiku-latest": (0.80, 4.00),
    "claude-3-7-sonnet-latest": (3.00, 15.00),
}


def estimate_cost_usd(model: str | None, input_tokens: int, output_tokens: int) -> float:
    """Estimate USD cost for a model call from token counts."""
    if not model:
        return 0.0
    in_rate, out_rate = _MODEL_PRICING_PER_1M.get(model, (0.50, 1.50))
    return round((input_tokens * in_rate + output_tokens * out_rate) / 1_000_000, 6)


def extract_token_usage(response: Any) -> tuple[int, int]:
    """Extract (input_tokens, output_tokens) from a LangChain AIMessage."""
    usage = getattr(response, "usage_metadata", None)
    if isinstance(usage, dict):
        return int(usage.get("input_tokens", 0)), int(usage.get("output_tokens", 0))
    return 0, 0


@dataclass
class TraceSpan:
    """Mutable span populated inside a traced node."""

    node_name: str
    trace_id: str
    thread_id: str
    model: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    status: str = "ok"
    latency_ms: int = 0

    def record_llm_response(self, response: Any, model: str | None = None) -> None:
        """Accumulate token usage from a LangChain response."""
        in_tok, out_tok = extract_token_usage(response)
        self.input_tokens += in_tok
        self.output_tokens += out_tok
        if model:
            self.model = model

    def to_dict(self) -> dict[str, Any]:
        """Serialize span to a NodeTrace dict for LangGraph state."""
        return {
            "node": self.node_name,
            "model": self.model,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cost_usd": estimate_cost_usd(self.model, self.input_tokens, self.output_tokens),
            "latency_ms": self.latency_ms,
        }


@asynccontextmanager
async def trace_node(
    node_name: str,
    thread_id: str,
    db: Any | None = None,
) -> AsyncIterator[TraceSpan]:
    """Measure node latency and persist trace metrics to SQLite if provided."""
    span = TraceSpan(
        node_name=node_name,
        trace_id=uuid.uuid4().hex[:16],
        thread_id=thread_id,
    )
    start = time.perf_counter()
    try:
        yield span
    except Exception:
        span.status = "error"
        raise
    finally:
        span.latency_ms = int((time.perf_counter() - start) * 1000)
        if db is not None:
            cost = estimate_cost_usd(span.model, span.input_tokens, span.output_tokens)
            await db.record_node_trace(
                trace_id=span.trace_id,
                thread_id=span.thread_id,
                node_name=span.node_name,
                model=span.model,
                input_tokens=span.input_tokens,
                output_tokens=span.output_tokens,
                cost_usd=cost,
                latency_ms=span.latency_ms,
                status=span.status,
            )
