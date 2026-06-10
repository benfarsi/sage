from __future__ import annotations
import os
import ollama

CHAT_MODEL = os.getenv("CHAT_MODEL", "llama3.1:8b")

_client: ollama.Client | None = None


def _get() -> ollama.Client:
    global _client
    if _client is None:
        _client = ollama.Client(host=os.getenv("OLLAMA_HOST", "http://localhost:11434"))
    return _client


def chat(messages: list[dict]) -> str:
    return _get().chat(model=CHAT_MODEL, messages=messages).message.content


def complete(prompt: str) -> str:
    return chat([{"role": "user", "content": prompt}])
