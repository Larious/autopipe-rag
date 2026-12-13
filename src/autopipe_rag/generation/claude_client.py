"""Grounded answer generators: Anthropic Claude API (structured JSON) and extractive fallback."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Protocol

from autopipe_rag.retrieval.base import RetrievedChunk
from autopipe_rag.schemas import CitationOut

# Approximate Claude Sonnet 4 API pricing (USD per 1M tokens)
CLAUDE_INPUT_USD_PER_M = 3.00
CLAUDE_OUTPUT_USD_PER_M = 15.00

SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
WORD_RE = re.compile(r"[a-z0-9_+#.-]+")


@dataclass
class GeneratedAnswer:
    status: str  # "answered" | "insufficient_evidence"
    answer: str
    citations: list[CitationOut]
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0
    provider: str = "extractive"


class AnswerGenerator(Protocol):
    provider_name: str

    def generate(self, query: str, chunks: list[RetrievedChunk]) -> GeneratedAnswer: ...


def _pick_best_sentence(query: str, text: str) -> str:
    sentences = [s.strip() for s in SENTENCE_SPLIT_RE.split(text.strip()) if s.strip()]
    if not sentences:
        return text.strip()[:220]
    q_terms = {w for w in WORD_RE.findall(query.lower()) if len(w) > 2}
    if not q_terms:
        return sentences[0]
    scored = []
    for idx, sent in enumerate(sentences):
        s_terms = set(WORD_RE.findall(sent.lower()))
        overlap = len(q_terms & s_terms)
        scored.append((overlap, -idx, sent))
    scored.sort(reverse=True)
    return scored[0][2]


class ExtractiveGroundedGenerator:
    """Zero-cost deterministic grounded generator for CI, offline demos, and API fallback."""

    def __init__(self) -> None:
        self.provider_name = "extractive"

    def generate(self, query: str, chunks: list[RetrievedChunk]) -> GeneratedAnswer:
        if not chunks:
            return GeneratedAnswer(
                status="insufficient_evidence",
                answer="Insufficient verified evidence in the indexed corpus to answer this query.",
                citations=[],
                provider=self.provider_name,
            )

        selected = chunks[:2]
        parts: list[str] = []
        citations: list[CitationOut] = []
        for ch in selected:
            quote = _pick_best_sentence(query, ch.content)
            parts.append(f"{quote} [{ch.chunk_id}]")
            citations.append(
                CitationOut(
                    chunk_id=ch.chunk_id,
                    source_path=ch.source_path,
                    section_heading=ch.section_heading,
                    quote=quote,
                )
            )

        return GeneratedAnswer(
            status="answered",
            answer=" ".join(parts),
            citations=citations,
            provider=self.provider_name,
        )


SYSTEM_PROMPT = """You are a strict evidence-grounded RAG assistant.
Answer the user's question using ONLY the provided context chunks.
Rules:
1. If the context does not directly contain verified evidence answering the question, return status="insufficient_evidence" and explain what is missing. NEVER invent or extrapolate skills, tools, or metrics not explicitly stated in the context.
2. Every factual claim in your answer MUST include an inline [chunk_id] citation matching a chunk in the context.
3. Every citation object MUST include an exact verbatim quote copied directly from that chunk.
4. Return ONLY valid JSON matching this schema:
{
  "status": "answered" | "insufficient_evidence",
  "answer": "Concise grounded response with inline [chunk_id] citations.",
  "citations": [
    {"chunk_id": "...", "quote": "exact verbatim substring from chunk"}
  ]
}"""


class ClaudeAnswerGenerator:
    """Anthropic Claude SDK generator enforcing structured JSON and verbatim citations."""

    def __init__(self, api_key: str, model: str = "claude-sonnet-4-20250514") -> None:
        import anthropic

        if not api_key:
            raise ValueError("ANTHROPIC_API_KEY is required when LLM_PROVIDER=claude")
        self.model = model
        self.provider_name = f"claude:{model}"
        self._client = anthropic.Anthropic(api_key=api_key)

    def generate(self, query: str, chunks: list[RetrievedChunk]) -> GeneratedAnswer:
        context_blocks = [
            f"[{c.chunk_id}] (source={c.source_path} | section={c.section_heading})\n{c.content}"
            for c in chunks
        ]
        user_prompt = f"Question:\n{query}\n\nRetrieved Context Chunks:\n" + "\n\n---\n\n".join(
            context_blocks
        )
        msg = self._client.messages.create(
            model=self.model,
            max_tokens=700,
            temperature=0.0,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_prompt}],
        )
        in_tok = int(getattr(msg.usage, "input_tokens", 0) or 0)
        out_tok = int(getattr(msg.usage, "output_tokens", 0) or 0)
        cost = (in_tok / 1_000_000 * CLAUDE_INPUT_USD_PER_M) + (
            out_tok / 1_000_000 * CLAUDE_OUTPUT_USD_PER_M
        )

        raw_text = "".join(
            block.text for block in msg.content if getattr(block, "type", "") == "text"
        ).strip()
        raw_text = re.sub(r"^```json\s*|\s*```$", "", raw_text, flags=re.S).strip()

        try:
            payload = json.loads(raw_text)
        except json.JSONDecodeError:
            return GeneratedAnswer(
                status="insufficient_evidence",
                answer="Model output failed strict JSON parsing; abstaining to prevent unverified output.",
                citations=[],
                input_tokens=in_tok,
                output_tokens=out_tok,
                estimated_cost_usd=round(cost, 6),
                provider=self.provider_name,
            )

        status = "answered" if payload.get("status") == "answered" else "insufficient_evidence"
        chunk_map = {c.chunk_id: c for c in chunks}
        citations: list[CitationOut] = []
        for item in payload.get("citations") or []:
            cid = str(item.get("chunk_id", ""))
            ch = chunk_map.get(cid)
            citations.append(
                CitationOut(
                    chunk_id=cid,
                    source_path=ch.source_path if ch else "",
                    section_heading=ch.section_heading if ch else "",
                    quote=str(item.get("quote", "")),
                )
            )

        return GeneratedAnswer(
            status=status,
            answer=str(payload.get("answer", "")).strip(),
            citations=citations,
            input_tokens=in_tok,
            output_tokens=out_tok,
            estimated_cost_usd=round(cost, 6),
            provider=self.provider_name,
        )


def create_generator(provider: str, api_key: str, model: str) -> AnswerGenerator:
    if provider == "claude" and api_key:
        return ClaudeAnswerGenerator(api_key=api_key, model=model)
    return ExtractiveGroundedGenerator()
