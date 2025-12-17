# app/services/tools/web_search_service.py
from __future__ import annotations
from typing import List, Dict

from ddgs import DDGS
from app.services.tools.base_tool_service import BaseToolService
from app.utils.logging import logger


class WebSearchService(BaseToolService):
    def search(self, query: str, max_results: int = 5) -> List[Dict[str, str]]:
        logger.info("WebSearchService.search | query=%r max_results=%d", query, max_results)

        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=max_results, backend="lite"))

        logger.info("WebSearchService.search | raw_results_count=%d", len(results))

        normalized: List[Dict[str, str]] = []
        for r in results:
            normalized.append({
                "title": r.get("title", ""),
                "url": r.get("href", r.get("url", "")),
                "snippet": r.get("body", r.get("snippet", "")),
            })

        if not normalized:
            logger.warning("WebSearchService.search | NO_RESULTS | query=%r", query)

        return normalized

    async def cleanup(self) -> None:
        logger.info("WebSearchService.cleanup | noop")
