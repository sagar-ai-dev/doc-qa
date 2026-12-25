"""Measure search, answers and refusals. Run: python -m eval.run_eval"""
import json
import os
from pathlib import Path

from docqa.answer import answer
from docqa.chunking import chunk_text, read_file
from docqa.retrieval import HybridIndex

ROOT = Path(__file__).parent.parent


def main():
    os.environ.pop("DOCQA_LLM_URL", None)  # always measure the offline mode
    chunks = [c for p in sorted((ROOT / "sample_docs").iterdir()) for c in chunk_text(p.name, read_file(p))]
    index = HybridIndex(chunks)
    questions = json.loads((ROOT / "eval" / "questions.json").read_text(encoding="utf-8"))

    for split in ("dev", "test"):
        rows = [q for q in questions if q["split"] == split]
        known = [q for q in rows if q["file"]]
        unknown = [q for q in rows if not q["file"]]
        print(f"\n{split}: {len(known)} questions with an answer, {len(unknown)} without; {len(chunks)} chunks")
        for mode in ("bm25", "chars", "hybrid"):
            first = 0
            for q in known:
                hits = index.search(q["q"], 1, mode)
                first += bool(hits) and hits[0].chunk.source == q["file"] and q["expect"] in hits[0].chunk.text
            print(f"  right chunk first, {mode:<7} {first}/{len(known)}")
        for threshold in (0.10, 0.15, 0.20, 0.25, 0.30):
            right = sum(q["expect"] in answer(index, q["q"], threshold=threshold).text for q in known)
            refused = sum(not answer(index, q["q"], threshold=threshold).found for q in unknown)
            print(f"  threshold {threshold:.2f}: right sentence {right}/{len(known)}, refused {refused}/{len(unknown)}")
        for q in rows:
            a = answer(index, q["q"])
            ok = (q["expect"] in a.text) if q["file"] else not a.found
            if not ok:
                print(f"  WRONG  {q['q']}  ->  {a.text}")


if __name__ == "__main__":
    main()
