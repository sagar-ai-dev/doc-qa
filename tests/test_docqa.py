import json
import shutil
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from docqa import answer as answer_module
from docqa.api import create_app
from docqa.chunking import Chunk, chunk_text, split_sentences
from docqa.retrieval import BM25, HybridIndex

SAMPLES = Path(__file__).parent.parent / "sample_docs"


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.delenv("DOCQA_LLM_URL", raising=False)


@pytest.fixture
def client(tmp_path):
    shutil.copytree(SAMPLES, tmp_path / "docs")
    return TestClient(create_app(tmp_path / "docs"))


def test_decimal_numbers_do_not_split_sentences():
    assert split_sentences("You get 0.42 euros. It is paid monthly.") == ["You get 0.42 euros.", "It is paid monthly."]


def test_chunks_overlap_by_one_sentence():
    chunks = chunk_text("a", "One two three. Four five six. Seven eight nine.", max_words=6)
    assert [c.text for c in chunks] == ["One two three. Four five six.", "Four five six. Seven eight nine."]


def test_bm25_prefers_the_rare_word():
    scores = BM25([["cat", "dog"], ["cat", "fish"], ["cat", "cat"]]).scores(["cat", "fish"])
    assert scores.index(max(scores)) == 1


def test_character_search_finds_another_word_ending():
    index = HybridIndex([Chunk("a", 1, ("I rimborsi arrivano a fine mese.",)), Chunk("b", 1, ("La mensa apre alle dodici.",))])
    assert index.search("rimborso", mode="bm25") == []
    assert index.search("rimborso")[0].chunk.source == "a"


def test_answer_has_its_source(client):
    data = client.post("/ask", json={"question": "Quanti giorni di ferie matura un dipendente?"}).json()
    assert data["found"] and "26" in data["answer"]
    assert data["sources"][0]["file"] == "regolamento_ferie.md"


def test_heading_is_never_part_of_the_answer(client):
    data = client.post("/ask", json={"question": "How much may a hotel cost per night?"}).json()
    assert data["answer"].startswith("Hotels may cost")


def test_unknown_question_is_refused(client):
    data = client.post("/ask", json={"question": "Who won the football match yesterday?"}).json()
    assert data["found"] is False and data["sources"] == []


def test_uploaded_file_can_be_asked(client):
    file = {"file": ("mensa.txt", "La mensa apre alle 12:15 ogni giorno.")}
    assert client.post("/documents", files=file).status_code == 201
    assert "12:15" in client.post("/ask", json={"question": "A che ora apre la mensa?"}).json()["answer"]
    assert client.post("/documents", files=file).status_code == 409


def test_bad_uploads_are_refused(client, tmp_path):
    post = lambda name, data: client.post("/documents", files={"file": (name, data)}).status_code
    assert post("virus.exe", b"x") == 415
    assert post("empty.txt", b"") == 422
    assert post("broken.pdf", b"not a pdf") == 422
    post("../../outside.txt", b"Some text here.")
    assert not (tmp_path.parent / "outside.txt").exists()
    assert "broken.pdf" not in client.get("/documents").json()


def test_no_documents(tmp_path):
    empty = TestClient(create_app(tmp_path / "none"))
    assert empty.post("/ask", json={"question": "Anything?"}).status_code == 409


def test_llm_gets_the_sources_and_errors_are_reported(client, monkeypatch):
    monkeypatch.setenv("DOCQA_LLM_URL", "http://llm.test/v1")
    sent = {}

    def fake_post(url, json, **kwargs):
        sent.update(url=url, body=json)
        return httpx.Response(200, request=httpx.Request("POST", url), json={"choices": [{"message": {"content": "50 euros [1]"}}]})

    monkeypatch.setattr(answer_module.httpx, "post", fake_post)
    question = {"question": "What is the daily meal limit abroad?"}
    data = client.post("/ask", json=question).json()
    assert data["answer"] == "50 euros [1]" and data["mode"] == "llm"
    assert sent["url"] == "http://llm.test/v1/chat/completions"
    assert "50 euros abroad" in json.dumps(sent["body"])

    def broken(*args, **kwargs):
        raise httpx.ConnectError("down")

    monkeypatch.setattr(answer_module.httpx, "post", broken)
    assert client.post("/ask", json=question).status_code == 502
