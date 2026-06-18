"""Load and chunk the Heliosnet engineering / standards corpus.

Markdown files are split into chunks at H2 (`##`) section boundaries; each chunk
keeps its document and section title so retrieval can cite an exact source. This
mirrors the chunking the `groundstation` mission-ops copilot uses over its ops
playbooks, so a citation here (`doc#section`) means the same thing there.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from .. import config


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc: str  # file stem, e.g. "std-thermal-control-0007"
    section: str  # H2 title
    text: str

    @property
    def citation(self) -> str:
        return f"{self.doc}#{self.section}"


def _split_sections(md: str) -> list[tuple[str, str]]:
    # Title (first H1) prefixes section text for context; chunk on H2.
    parts = re.split(r"^##\s+(.+)$", md, flags=re.MULTILINE)
    out: list[tuple[str, str]] = []
    # parts[0] is the preamble (H1 + intro); pairs follow as (title, body).
    for i in range(1, len(parts), 2):
        title = parts[i].strip()
        body = parts[i + 1].strip() if i + 1 < len(parts) else ""
        if body:
            out.append((title, body))
    return out


def load_chunks(corpus_dir: Path | None = None) -> list[Chunk]:
    corpus_dir = corpus_dir or config.CORPUS_DIR
    chunks: list[Chunk] = []
    for path in sorted(corpus_dir.glob("*.md")):
        doc = path.stem
        for title, body in _split_sections(path.read_text()):
            chunks.append(
                Chunk(
                    chunk_id=f"{doc}#{title}",
                    doc=doc,
                    section=title,
                    text=f"{title}\n{body}",
                )
            )
    return chunks
