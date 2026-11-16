"""Read-only literature search through a literature search MCP server."""

from __future__ import annotations

import asyncio
import json
import re

from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client

from orr_agent.config import Settings


COVERAGE_NOTE = (
    "This library was built for other projects and holds full text for only a small share of the "
    "papers in the ORR dataset. A missing hit says nothing about what the wider literature reports."
)
SNIPPET_LIMIT = 500
_REFERENCE_LIST = re.compile(r"(?:\b\d{4}\b[.,;:]?\s*\S+\s*(?:\(\d+\))?:\s*\w?\d+.*){2}|\bet al\.,.*\bet al\.,")
_INLINE_TAGS = re.compile(r"</?su[bp]>", re.I)


async def _call(settings: Settings, query: str) -> dict:
    headers = {"Host": settings.rag_mcp_host} if settings.rag_mcp_host else None
    async with streamablehttp_client(settings.rag_mcp_url, headers=headers) as (read, write, _):
        async with ClientSession(read, write) as session:
            await session.initialize()
            result = await session.call_tool("search_literature", {"query": query})
    if result.isError:
        raise RuntimeError(result.content[0].text if result.content else "search_literature failed")
    if result.structuredContent:
        return result.structuredContent
    return json.loads(result.content[0].text)


def _hits(payload: dict, limit: int) -> list[dict]:
    seen, hits = set(), []
    for item in payload.get("results") or []:
        name = item.get("document_name") or ""
        children = item.get("matched_children") or []
        first = children[0] if children else {}
        text = first.get("content") if isinstance(first, dict) else first
        passage = _INLINE_TAGS.sub("", " ".join(str(text or item.get("parent_excerpt") or "").split()))[:SNIPPET_LIMIT]
        if name in seen or _REFERENCE_LIST.search(passage):
            continue
        seen.add(name)
        hits.append({"document": name, "doi": item.get("doi"), "passage": passage})
        if len(hits) == limit:
            break
    return hits


def search(settings: Settings, query: str, limit: int = 5) -> dict:
    """Passages for a query, or a plain statement that the library is unavailable."""
    try:
        payload = asyncio.run(_call(settings, query))
    except Exception as exc:
        return {"available": False, "reason": f"{type(exc).__name__}: {exc}", "hits": []}
    return {"available": True, "coverage_note": COVERAGE_NOTE, "hits": _hits(payload, limit)}
