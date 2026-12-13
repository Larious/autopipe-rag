"""Heading-aware Markdown chunker with YAML frontmatter and SHA-256 hashing."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ParsedDocument:
    doc_id: str
    source_path: str
    content_sha256: str
    doc_type: str
    role_tags: list[str]
    title: str
    body: str


@dataclass
class ChunkDraft:
    chunk_id: str
    doc_id: str
    chunk_index: int
    section_heading: str
    content: str
    token_count: int
    metadata: dict[str, Any] = field(default_factory=dict)


FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n", flags=re.S)
HEADING_RE = re.compile(r"^(#{1,3})\s+(.+?)\s*$")
SLUG_RE = re.compile(r"[^a-z0-9]+")


def sha256_text(text: str) -> str:
    normalised = text.replace("\r\n", "\n").strip()
    return hashlib.sha256(normalised.encode("utf-8")).hexdigest()


def slugify(text: str, max_len: int = 36) -> str:
    slug = SLUG_RE.sub("-", text.lower()).strip("-")
    return slug[:max_len].strip("-") or "section"


def parse_frontmatter(raw: str) -> tuple[dict[str, Any], str]:
    """Parse lightweight flat YAML frontmatter without requiring PyYAML."""
    match = FRONTMATTER_RE.match(raw.replace("\r\n", "\n"))
    if not match:
        return {}, raw.replace("\r\n", "\n")

    meta: dict[str, Any] = {}
    for line in match.group(1).splitlines():
        line = line.strip()
        if not line or line.startswith("#") or ":" not in line:
            continue
        key, val = line.split(":", 1)
        key = key.strip()
        val = val.strip()
        if val.startswith("[") and val.endswith("]"):
            items = [x.strip().strip("\"'") for x in val[1:-1].split(",") if x.strip()]
            meta[key] = items
        else:
            meta[key] = val.strip("\"'")

    body = raw.replace("\r\n", "\n")[match.end() :]
    return meta, body


def parse_document(
    source_path: str,
    raw_content: str,
    doc_id: str | None = None,
    doc_type: str | None = None,
    role_tags: list[str] | None = None,
) -> ParsedDocument:
    fm, body = parse_frontmatter(raw_content)
    resolved_doc_id = doc_id or str(fm.get("doc_id") or slugify(source_path, max_len=48))
    resolved_type = doc_type or str(fm.get("doc_type") or "project_doc")
    fm_tags = fm.get("role_tags")
    resolved_tags: list[str] = (
        list(role_tags) if role_tags else (list(fm_tags) if isinstance(fm_tags, list) else [])
    )

    title = resolved_doc_id
    for line in body.splitlines():
        m = HEADING_RE.match(line)
        if m and len(m.group(1)) == 1:
            title = m.group(2).strip()
            break

    return ParsedDocument(
        doc_id=resolved_doc_id,
        source_path=source_path,
        content_sha256=sha256_text(raw_content),
        doc_type=resolved_type,
        role_tags=resolved_tags,
        title=title,
        body=body.strip(),
    )


def chunk_document(
    doc: ParsedDocument,
    max_words: int = 240,
    overlap_words: int = 35,
) -> list[ChunkDraft]:
    """Split a Markdown document along ## / ### headings with word-window fallback."""
    sections: list[tuple[str, list[str]]] = []
    current_heading = doc.title
    current_lines: list[str] = []

    for line in doc.body.splitlines():
        m = HEADING_RE.match(line)
        if m:
            level = len(m.group(1))
            heading_text = m.group(2).strip()
            if level == 1:
                current_heading = heading_text
                continue
            if current_lines and "".join(current_lines).strip():
                sections.append((current_heading, current_lines))
            current_heading = heading_text
            current_lines = []
        else:
            current_lines.append(line)

    if current_lines and "".join(current_lines).strip():
        sections.append((current_heading, current_lines))

    if not sections and doc.body.strip():
        sections = [(doc.title, doc.body.splitlines())]

    drafts: list[ChunkDraft] = []
    chunk_index = 0
    for heading, lines in sections:
        text = "\n".join(lines).strip()
        if not text:
            continue
        words = text.split()
        if len(words) <= max_words:
            windows = [text]
        else:
            windows = []
            step = max(1, max_words - overlap_words)
            for start in range(0, len(words), step):
                part = " ".join(words[start : start + max_words]).strip()
                if part:
                    windows.append(part)
                if start + max_words >= len(words):
                    break

        sec_slug = slugify(heading, max_len=28)
        for win_idx, win_text in enumerate(windows):
            suffix = f"-{win_idx}" if len(windows) > 1 else ""
            chunk_id = f"{doc.doc_id}::{sec_slug}{suffix}"
            drafts.append(
                ChunkDraft(
                    chunk_id=chunk_id,
                    doc_id=doc.doc_id,
                    chunk_index=chunk_index,
                    section_heading=heading,
                    content=win_text,
                    token_count=int(round(len(win_text.split()) * 1.3)),
                    metadata={
                        "doc_title": doc.title,
                        "source_path": doc.source_path,
                        "doc_type": doc.doc_type,
                        "role_tags": doc.role_tags,
                    },
                )
            )
            chunk_index += 1

    return drafts
