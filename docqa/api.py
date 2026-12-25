"""Web API and page. Run: uvicorn docqa.api:app"""
from __future__ import annotations

import os
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .answer import answer
from .chunking import Chunk, chunk_text, read_file
from .retrieval import HybridIndex

ALLOWED = {".txt", ".md", ".pdf"}
MAX_BYTES = 10 * 1024 * 1024


class Library:
    """The files in one folder and the search index built from them."""

    def __init__(self, folder: Path):
        self.folder = folder
        self.folder.mkdir(parents=True, exist_ok=True)
        self.index: HybridIndex | None = None
        self.rebuild()

    def files(self) -> list[Path]:
        return sorted(p for p in self.folder.iterdir() if p.suffix.lower() in ALLOWED)

    def rebuild(self) -> None:
        chunks: list[Chunk] = []
        for path in self.files():
            chunks += chunk_text(path.name, read_file(path))
        self.index = HybridIndex(chunks) if chunks else None


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=500)


def create_app(folder: str | Path) -> FastAPI:
    app = FastAPI(title="Doc QA")
    library = Library(Path(folder))

    @app.get("/")
    def page():
        return FileResponse(Path(__file__).parent / "static" / "index.html")

    @app.get("/documents")
    def documents():
        return [p.name for p in library.files()]

    @app.post("/documents", status_code=201)
    def upload(file: UploadFile):
        name = Path(file.filename or "").name  # drops any folder part, such as ../
        if Path(name).suffix.lower() not in ALLOWED:
            raise HTTPException(415, "Only .txt, .md and .pdf files")
        data = file.file.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES:
            raise HTTPException(413, "File is larger than 10 MB")
        target = library.folder / name
        if target.exists():
            raise HTTPException(409, "A file with this name is already there")
        target.write_bytes(data)
        try:
            if not chunk_text(name, read_file(target)):
                raise ValueError("no text")
        except Exception as error:
            target.unlink()
            raise HTTPException(422, "No readable text in this file") from error
        library.rebuild()
        return {"name": name}

    @app.post("/ask")
    def ask(body: Question):
        if library.index is None:
            raise HTTPException(409, "Add a document first")
        try:
            result = answer(library.index, body.question)
        except httpx.HTTPError as error:
            raise HTTPException(502, "The language model did not answer") from error
        return {
            "answer": result.text,
            "found": result.found,
            "mode": result.mode,
            "sources": [
                {"file": h.chunk.source, "chunk": h.chunk.number, "text": h.chunk.text}
                for h in result.sources
            ],
        }

    return app


app = create_app(os.getenv("DOCQA_FOLDER", "sample_docs"))
