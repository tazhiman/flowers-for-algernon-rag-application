"""Step 2: entries -> chunks small enough for the embedding model.

A chunk never crosses an entry boundary, so each one has exactly one date. Long
entries are packed paragraph by paragraph, and consecutive chunks share their
boundary paragraph when it is short, so an exchange isn't cut in half.
"""

import re
from collections.abc import Callable
from dataclasses import dataclass

from rag.extract import Entry, Paragraph


@dataclass
class Chunk:
    id: str
    entry_id: str
    label: str
    report: str
    page: int
    text: str

    @property
    def embedded_text(self) -> str:
        """What gets embedded: the passage plus where it sits in the book."""
        return f"{self.label}. {self.text}"


def split_long(paragraph: Paragraph, limit: int, count: Callable[[str], int]) -> list[Paragraph]:
    if count(paragraph.text) <= limit:
        return [paragraph]
    pieces, current = [], ""
    for sentence in re.split(r"(?<=[.!?]) +", paragraph.text):
        if current and count(f"{current} {sentence}") > limit:
            pieces.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    return [Paragraph(text, paragraph.page) for text in [*pieces, current]]


def chunk_entry(entry: Entry, max_tokens: int, count: Callable[[str], int]) -> list[Chunk]:
    limit = max_tokens - count(f"{entry.label}. ")
    paragraphs = [piece for p in entry.paragraphs for piece in split_long(p, limit, count)]

    def size(group):
        return count("\n".join(p.text for p in group))

    groups, current = [], []
    for paragraph in paragraphs:
        if current and size([*current, paragraph]) > limit:
            groups.append(current)
            last = current[-1]
            overlap = len(current) > 1 and count(last.text) < limit / 4
            current = [last] if overlap and size([last, paragraph]) <= limit else []
        current.append(paragraph)
    if current:
        groups.append(current)

    return [
        Chunk(
            id=f"{entry.id}#{n}",
            entry_id=entry.id,
            label=entry.label,
            report=entry.report,
            page=group[0].page,
            text="\n".join(p.text for p in group),
        )
        for n, group in enumerate(groups, start=1)
    ]
