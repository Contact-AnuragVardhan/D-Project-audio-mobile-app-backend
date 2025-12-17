# app/services/ollama_service.py
from __future__ import annotations

import json
import os
from typing import AsyncGenerator, Dict, List, Optional

import httpx

from app.utils.logging import logger


class OllamaService:
    """
    Thin client around Ollama's HTTP API.
    - Keeps Ollama logic out of your endpoints.
    - Supports streaming token chunks.
    """

    def __init__(
        self,
        host: Optional[str] = None,
        model: Optional[str] = None,
    ) -> None:
        self.host = (host or os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")).rstrip("/")
        self.model = model or os.getenv("OLLAMA_MODEL", "qwen2.5:7b-instruct")

    async def health(self) -> Dict[str, object]:
        """
        Returns basic connectivity info.
        """
        url = f"{self.host}/api/tags"
        async with httpx.AsyncClient(timeout=5) as client:
            r = await client.get(url)
            r.raise_for_status()
            data = r.json()
        return {"host": self.host, "model": self.model, "tags": data}

    async def chat(self, messages: List[Dict[str, str]]) -> str:
        url = f"{self.host}/api/chat"
        payload = {"model": self.model, "messages": messages, "stream": False}
        async with httpx.AsyncClient(timeout=60) as client:
            r = await client.post(url, json=payload)
            r.raise_for_status()
            return r.json()["message"]["content"]

    """
        Streams assistant tokens from Ollama using /api/chat with stream=true.
        Yields token chunks as strings.
    """
    async def stream_answer(
        self,
        user_text: str,
        system_prompt: str = "You are a helpful assistant. Keep answers concise.",
    ) -> AsyncGenerator[str, None]:
        messages: List[Dict[str, str]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_text},
        ]

        url = f"{self.host}/api/chat"
        payload = {"model": self.model, "messages": messages, "stream": True}

        logger.info("Ollama stream start | host=%s model=%s", self.host, self.model)

        async with httpx.AsyncClient(timeout=None) as client:
            r = await client.post(url, json=payload)
            r.raise_for_status()

            async for line in r.aiter_lines():
                if not line:
                    continue

                # Ollama streams JSON objects one per line
                obj = json.loads(line)

                if obj.get("done"):
                    break

                token = obj.get("message", {}).get("content", "")
                if token:
                    yield token

        logger.info("Ollama stream done")

    async def stream_answer_from_messages(
            self,
            messages: List[Dict[str, str]],
    ) -> AsyncGenerator[str, None]:
        url = f"{self.host}/api/chat"
        payload = {"model": self.model, "messages": messages, "stream": True}

        logger.info("Ollama stream start | host=%s model=%s", self.host, self.model)

        async with httpx.AsyncClient(timeout=None) as client:
            r = await client.post(url, json=payload)
            r.raise_for_status()

            async for line in r.aiter_lines():
                if not line:
                    continue
                obj = json.loads(line)
                if obj.get("done"):
                    break
                token = obj.get("message", {}).get("content", "")
                if token:
                    yield token

        logger.info("Ollama stream done")

