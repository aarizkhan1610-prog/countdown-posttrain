"""Tiny helper for sampling from any OpenAI-compatible endpoint.

Works with `vllm serve <model>` locally, or with a hosted API. Configure with
environment variables:
    OPENAI_BASE_URL   e.g. http://localhost:8000/v1
    OPENAI_API_KEY    anything for local vLLM
"""

from __future__ import annotations

import asyncio

from openai import AsyncOpenAI


async def sample_many(
    model: str,
    prompts: list[list[dict]],
    n: int = 1,
    temperature: float = 1.0,
    max_tokens: int = 1024,
    concurrency: int = 32,
) -> list[list[str]]:
    """Return n completions for each chat prompt, in order."""
    client = AsyncOpenAI()
    sem = asyncio.Semaphore(concurrency)

    async def one(messages: list[dict]) -> list[str]:
        async with sem:
            resp = await client.chat.completions.create(
                model=model, messages=messages, n=n, temperature=temperature, max_tokens=max_tokens
            )
            return [c.message.content or "" for c in resp.choices]

    return await asyncio.gather(*(one(p) for p in prompts))
