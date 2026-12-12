#!/usr/bin/env python3
"""Benchmark the streaming endpoint: TTFT, latency, throughput.

Measures time-to-first-token (the number users actually feel) plus
total latency and approximate output tokens/sec, at a given
concurrency. Token counts are approximate (whitespace-split of the
streamed text) because the SSE stream does not carry token ids.

Run it against a GPU-backed server for real numbers:

    python scripts/benchmark.py --url http://localhost:8000 \
        --requests 50 --concurrency 5 --max-tokens 128
"""

import argparse
import concurrent.futures
import json
import statistics
import time

import httpx


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(pct / 100 * len(ordered))))
    return ordered[idx]


def parse_sse_delta(line: str) -> str | None:
    """Extract the text delta from one SSE line, or None."""
    if not line.startswith("data:"):
        return None
    payload = line[len("data:"):].strip()
    if payload == "[DONE]":
        return None
    try:
        return json.loads(payload).get("text", "")
    except json.JSONDecodeError:
        return None


def one_request(url: str, prompt: str, max_tokens: int) -> dict:
    start = time.monotonic()
    ttft = None
    text_parts: list[str] = []
    status = 0
    with httpx.Client(timeout=300.0) as client:
        with client.stream(
            "POST",
            f"{url}/generate/stream",
            json={"prompt": prompt, "max_tokens": max_tokens, "temperature": 0.0},
        ) as resp:
            status = resp.status_code
            for line in resp.iter_lines():
                delta = parse_sse_delta(line)
                if delta:
                    if ttft is None:
                        ttft = time.monotonic() - start
                    text_parts.append(delta)
    total = time.monotonic() - start
    text = "".join(text_parts)
    return {
        "status": status,
        "ttft_seconds": ttft,
        "latency_seconds": total,
        "approx_tokens": len(text.split()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark /generate/stream")
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--requests", type=int, default=20)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument(
        "--prompt",
        default="Explain how continuous batching works in LLM serving.",
    )
    parser.add_argument("--json", action="store_true", help="emit JSON summary")
    args = parser.parse_args()

    start = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        results = list(
            pool.map(
                lambda _: one_request(args.url, args.prompt, args.max_tokens),
                range(args.requests),
            )
        )
    wall = time.monotonic() - start

    ok = [r for r in results if r["status"] == 200 and r["ttft_seconds"] is not None]
    ttfts = [r["ttft_seconds"] for r in ok]
    latencies = [r["latency_seconds"] for r in ok]
    tokens = sum(r["approx_tokens"] for r in ok)
    summary = {
        "requests": args.requests,
        "succeeded": len(ok),
        "concurrency": args.concurrency,
        "wall_seconds": round(wall, 2),
        "throughput_req_per_sec": round(len(ok) / wall, 2) if wall else 0,
        "approx_output_tokens_per_sec": round(tokens / wall, 1) if wall else 0,
        "ttft_p50_seconds": round(percentile(ttfts, 50), 3),
        "ttft_p95_seconds": round(percentile(ttfts, 95), 3),
        "latency_p50_seconds": round(percentile(latencies, 50), 3),
        "latency_p95_seconds": round(percentile(latencies, 95), 3),
        "latency_mean_seconds": round(statistics.mean(latencies), 3) if latencies else 0,
    }
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        for key, value in summary.items():
            print(f"{key}: {value}")


if __name__ == "__main__":
    main()
