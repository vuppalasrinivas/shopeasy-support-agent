"""Split markdown policy documents into one chunk per `##` section.

Policy sections are short and self-contained, so a section is a natural retrieval unit.
Each chunk starts with "<doc title> - <section>" so it keeps its context when it is
embedded and when it is shown to the LLM on its own.
"""

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Chunk:
    id: str  # "<doc_id>#<section-slug>", stable even if sections are reordered
    doc_id: str
    doc_title: str
    section: str
    content: str

    @property
    def content_hash(self) -> str:
        return hashlib.sha256(self.content.encode()).hexdigest()


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def chunk_markdown(doc_id: str, markdown: str) -> list[Chunk]:
    title = None
    sections: list[tuple[str, list[str]]] = []

    for line in markdown.splitlines():
        if line.startswith("# "):
            title = line[2:].strip()
        elif line.startswith("## "):
            sections.append((line[3:].strip(), []))
        elif sections:
            sections[-1][1].append(line)
        elif line.strip():
            # Text before the first "##" becomes an "Overview" section.
            sections.append(("Overview", [line]))

    if title is None:
        raise ValueError(f"{doc_id}: missing '# Title' line")

    chunks = []
    for section, lines in sections:
        body = "\n".join(lines).strip()
        if not body:
            continue
        chunks.append(
            Chunk(
                id=f"{doc_id}#{slugify(section)}",
                doc_id=doc_id,
                doc_title=title,
                section=section,
                content=f"{title} - {section}\n\n{body}",
            )
        )

    ids = [c.id for c in chunks]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{doc_id}: two sections produce the same chunk id")
    return chunks


def load_chunks(policies_dir: Path) -> list[Chunk]:
    chunks = []
    for path in sorted(policies_dir.glob("*.md")):
        chunks.extend(chunk_markdown(path.stem, path.read_text()))
    return chunks
