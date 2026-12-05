"""Adapters for models behind an OpenAI-style server (the `openai` kind in configs/models.yaml): the
decider, the chat-only brain and the VLM. Each takes the candidate's ModelSpec (server, served name,
request extras); a caller's explicit url / model wins, as the old flags did.
"""

from __future__ import annotations

from typing import Optional

from roplay.models.config import ModelSpec


def openai_decider(spec: ModelSpec, url: Optional[str] = None, model: Optional[str] = None,
                   extra: Optional[dict] = None, timeout: float = 60.0, **kw):
    """The tool brain's client (roplay.orchestrator.decider.OpenAIDecider). `extra`: the request
    fields the server needs (Edge-LLM: thinking off, no llama.cpp-only cache_prompt); default the
    candidate's."""
    from roplay.orchestrator.decider import OpenAIDecider

    return OpenAIDecider(url=spec.chat_url if url is None else url,
                         model=spec["served_name"] if model is None else model,
                         extra=dict(spec.get("extra") or {}) if extra is None else extra, timeout=timeout, **kw)


def chat_brain(spec: ModelSpec, url: Optional[str] = None, model: Optional[str] = None, **kw):
    """The chat-only brain (--brain llm: roplay.voice.loop.OpenAICompatBrain)."""
    from roplay.voice.loop import OpenAICompatBrain

    return OpenAICompatBrain(spec.chat_url if url is None else url, model=spec["served_name"] if model is None else model, **kw)


def chat_vlm(spec: ModelSpec, url: Optional[str] = None, model: Optional[str] = None, **kw):
    """The eyes' VLM on a chat server (roplay.perception.eyes.vlm.ChatVlm; base URL .../v1)."""
    from roplay.perception.eyes.vlm import ChatVlm

    return ChatVlm(spec.server + "/v1" if url is None else url, model=spec["served_name"] if model is None else model, **kw)
