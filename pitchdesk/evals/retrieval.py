"""Measure how often retrieval finds the right course for a customer question.

Run `node scripts/knowledge.mjs` in the repository root first, then
`python -m evals.retrieval` in this folder. It uses the offline hashing
embeddings, so the result is a keyword baseline and not a score for live models.
"""
import json
import tempfile
from pathlib import Path

from backend.knowledge import Knowledge

ROOT = Path(__file__).resolve().parents[2]
QUESTIONS = ("What is the fee for {title}?", "How long is the {title} programme?", "What will I learn in {title}?")


def evaluate(documents, titles, questions=QUESTIONS):
    """Return the question count, hit rate at 1 and 4 results, and the missed questions."""
    top1 = top4 = 0
    missed = []
    with tempfile.TemporaryDirectory() as folder:
        knowledge = Knowledge(Path(folder) / "qdrant")
        try:
            for name, text in documents.items():
                knowledge.ingest("eval", name, text)
            for title in titles:
                for question in questions:
                    query = question.format(title=title)
                    hits = [title in item["text"] for item in knowledge.search("eval", query)]
                    top1 += any(hits[:1])
                    top4 += any(hits)
                    if not any(hits):
                        missed.append(query)
        finally:
            knowledge.client.close()
    total = len(titles) * len(questions)
    return {"questions": total, "hit@1": round(top1 / total, 3), "hit@4": round(top4 / total, 3), "missed": missed}


def main():
    courses = json.loads((ROOT / "src/data/courses.json").read_text(encoding="utf-8"))
    documents = {path.name: path.read_text(encoding="utf-8")
                 for path in sorted((ROOT / "knowledge-output").glob("*.txt"))}
    if not documents:
        raise SystemExit("Run `node scripts/knowledge.mjs` in the repository root first.")
    print(json.dumps(evaluate(documents, [course["title"] for course in courses]), indent=2))


if __name__ == "__main__":
    main()
