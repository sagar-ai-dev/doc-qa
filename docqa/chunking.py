"""Read files and split them into overlapping chunks of whole sentences."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-ZÀ-Ý0-9\"'])")


@dataclass(frozen=True)
class Chunk:
    source: str   # file name
    number: int   # position of the chunk in the file, from 1
    sentences: tuple[str, ...]

    @property
    def text(self) -> str:
        return " ".join(self.sentences)


def read_file(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader

        return "\n\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
    return path.read_text(encoding="utf-8")


def split_sentences(text: str) -> list[str]:
    """Blank lines and headings always end a sentence; so do . ! and ?"""
    sentences = []
    for block in re.split(r"\n\s*\n", text):
        block = " ".join(re.sub(r"^#+\s*", "", line).strip() for line in block.splitlines())
        sentences += [s.strip() for s in SENTENCE_END.split(block) if s.strip()]
    return sentences


def chunk_text(source: str, text: str, max_words: int = 50, overlap: int = 1) -> list[Chunk]:
    """Pack sentences into chunks of about max_words.

    The last `overlap` sentences are repeated in the next chunk, so that a fact
    split over two sentences is not cut in half.
    """
    chunks: list[Chunk] = []
    current: list[str] = []
    for sentence in split_sentences(text):
        size = sum(len(s.split()) for s in current) + len(sentence.split())
        if current and size > max_words:
            chunks.append(Chunk(source, len(chunks) + 1, tuple(current)))
            current = current[-overlap:] if overlap else []
        current.append(sentence)
    if current:
        chunks.append(Chunk(source, len(chunks) + 1, tuple(current)))
    return chunks
