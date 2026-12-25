# Doc QA: ask questions about your own documents

A small retrieval-augmented question answering app in Python. You add text, Markdown or PDF files, ask a question in Italian or English, and get an answer together with the passage it came from. If the documents do not contain the answer, it tries to say so instead of guessing.

It works offline with no API key. If you connect a language model, the model writes the answer from the passages that were found.

## Run it

```bash
pip install -r requirements.txt
uvicorn docqa.api:app
```

Open http://localhost:8000 and try "Quanti giorni di ferie matura un dipendente?". The three sample documents belong to an invented company.

With a language model (any server with the OpenAI chat format, for example Ollama):

```bash
export DOCQA_LLM_URL=http://localhost:11434/v1
export DOCQA_LLM_MODEL=llama3.1
export DOCQA_LLM_KEY=...        # only if the server needs one
```

## How it works

1. **Chunking** (`docqa/chunking.py`): splits files into passages of about 50 words. Each passage repeats the last sentence of the one before.
2. **Search** (`docqa/retrieval.py`): BM25, written from scratch, finds exact words. TF-IDF on character n-grams finds other word endings and typos. Reciprocal rank fusion joins the two rankings.
3. **Answer** (`docqa/answer.py`): returns the closest sentence, or sends the passages to the language model. Below a similarity of 0.25 it refuses.
4. **API and page** (`docqa/api.py`): FastAPI with `GET /documents`, `POST /documents` and `POST /ask`.

## Results

`python -m eval.run_eval` runs 30 hand-written questions on the sample documents in offline mode. The refusal threshold was chosen on the 11 "dev" questions only. The table shows the 19 "test" questions.

| Test questions | Result |
|---|---|
| Right passage ranked first, BM25 only | 10 of 13 |
| Right passage ranked first, character n-grams only | 13 of 13 |
| Right passage ranked first, hybrid | 12 of 13 |
| Right sentence given as the answer | 12 of 13 |
| Refused when there is no answer | 5 of 6 |

The set is small, so one question more or less means little. Here hybrid search did not beat character n-grams alone. It should be compared again on a larger collection.

## Limits

- The question and the document must be in the same language. Multilingual embeddings would fix this.
- Offline mode returns one sentence, so it can miss a detail in the next one. Asked about a hotel in Milan, it gives the general price limit, not the one for Milan.
- Scanned PDFs without a text layer are refused.
- There is no login. Do not put it on the public internet with private documents.

## Tests

```bash
python -m pytest
```

## Author

Sagar Lal. Built with AI assistance.
