"""Chat model factory, so the agent can be pointed at a different provider from config."""
from __future__ import annotations

import os
from typing import Any

from agent.config import Settings


def make_llm(cfg: Settings) -> Any:
    provider, sep, model = cfg.llm_model.partition(":")
    if not sep or not model:
        raise ValueError(f"LLM_MODEL must look like provider:model, got {cfg.llm_model!r}")

    if provider == "google":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(model=model, temperature=cfg.temperature)

    if provider == "openai":
        from langchain_openai import ChatOpenAI

        # OpenAI reasoning models only accept the default temperature, so it isn't passed.
        kwargs: dict[str, Any] = {}
        if cfg.reasoning_effort:
            kwargs["reasoning_effort"] = cfg.reasoning_effort
        return ChatOpenAI(model=model, **kwargs)

    if provider == "github":
        # GitHub Models: OpenAI-compatible and free within its rate limits. In Actions the
        # workflow's own GITHUB_TOKEN works once the job has `models: read`.
        # Model ids carry the publisher, e.g. github:openai/gpt-4.1-mini.
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=model,
            api_key=os.getenv("GITHUB_TOKEN", ""),
            base_url="https://models.github.ai/inference",
            temperature=cfg.temperature,
            # free tier allows only a few requests a minute; the client backs off on 429
            max_retries=6,
        )

    raise ValueError(f"unknown LLM provider {provider!r} (expected google, openai or github)")


def json_output(llm: Any, cfg: Settings, name: str, schema: dict[str, Any]) -> Any:
    """Have the provider enforce a JSON schema on the reply, where it supports that.

    OpenAI's strict json_schema mode guarantees the shape, so the answer can't end up
    outside the JSON object. Other providers still rely on the prompt and the tolerant parser.
    """
    provider, _, model = cfg.llm_model.partition(":")
    if provider == "openai" or (provider == "github" and model.startswith("openai/")):
        return llm.bind(response_format={
            "type": "json_schema",
            "json_schema": {"name": name, "strict": True, "schema": schema},
        })
    return llm
