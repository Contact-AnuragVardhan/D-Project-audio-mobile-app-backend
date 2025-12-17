#app/services/agent_service.py
from __future__ import annotations
import re
from typing import AsyncGenerator, Optional, List, Dict
from app.utils.logging import logger
import json
import uuid
from app.services.tools.tool_registry import TOOLS

class AgentService:
    def __init__(self, ollama, web_search):
        self.ollama = ollama
        self.web_search = web_search

    def _needs_web(self, text: str) -> bool:
        t = text.lower()
        # simple heuristic (fast + good enough to start)
        triggers = [
            "latest", "today", "now", "current", "this week", "price", "news",
            "release", "update", "stock", "weather", "who is the current",
        ]
        return any(x in t for x in triggers)

    def _tools_prompt(self) -> str:
        return json.dumps(TOOLS)

    def _format_web_results(self, results: List[Dict[str, str]]) -> str:
        lines = []
        for i, r in enumerate(results, 1):
            lines.append(f"{i}. {r['title']}\nURL: {r['url']}\nSnippet: {r['snippet']}")
        return "\n\n".join(lines)

    async def stream_answer(self, user_text: str) -> AsyncGenerator[str, None]:
        # 1) optional tool phase
        tool_context: Optional[str] = None
        if self._needs_web(user_text):
            results = self.web_search.search(user_text, max_results=5)
            if results:
                logger.info(
                    "AgentService | web_search_used=%s results_count=%d",
                    bool(results),
                    len(results),
                )
                tool_context = self._format_web_results(results)
            else:
                logger.info("AgentService | web_search_used=%s results is none", False)
                tool_context = None

        # 2) final answer phase (stream)
        system = "You are a helpful assistant. If web results are provided, use them and cite URLs briefly."
        messages = [{"role": "system", "content": system}]

        if tool_context:
            messages.append({"role": "system", "content": f"Web search results:\n{tool_context}"})

        messages.append({"role": "user", "content": user_text})

        async for tok in self.ollama.stream_answer_from_messages(messages):
            yield tok
