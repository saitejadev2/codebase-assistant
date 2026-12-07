"""Run a small exact cosine retrieval experiment using the configured model."""

from math import fsum

from dotenv import load_dotenv

from app.chunking import chunk_source
from app.embeddings import get_embedding_pipeline
from app.source import SourceFile


EXAMPLES = {
    "maths.py": '''def factorial(n):
    """Multiply the integers from one through n."""
    result = 1
    for i in range(2, n + 1):
        result *= i
    return result
''',
    "files.py": '''def read_json(path):
    """Load a JSON document from disk."""
    with open(path, encoding="utf-8") as source:
        return json.load(source)
''',
    "clock.py": '''def current_utc():
    """Return the current time in UTC."""
    return datetime.now(timezone.utc)
''',
}
QUESTIONS = {
    "How do I calculate the factorial of a number?": "factorial",
    "Where can I deserialize a JSON file?": "read_json",
}


def main() -> None:
    load_dotenv()
    pipeline = get_embedding_pipeline()
    chunks = [
        chunk
        for path, source in EXAMPLES.items()
        for chunk in chunk_source(SourceFile(
            repository_id="demo", path=path, content=source, size_bytes=len(source.encode("utf-8"))
        )).chunks
    ]
    batch = pipeline.embed_chunks(chunks)
    if batch.failures:
        raise SystemExit(f"Could not embed demo chunks: {batch.failures}")
    print(f"{batch.model.name} · {batch.model.dimensions} dimensions · cosine similarity")
    for question, expected in QUESTIONS.items():
        query = pipeline.embed_query(question)
        scores = [
            (fsum(a * b for a, b in zip(query.vector, record.vector, strict=True)),
             record.chunk.qualified_name)
            for record in batch.records
        ]
        ranked = sorted(scores, key=lambda item: item[0], reverse=True)
        print(question)
        for rank, (score, name) in enumerate(ranked, start=1):
            print(f"  {rank}. {name}  {score:.4f}")
        print(f"  Expected {expected}: {'top hit' if ranked[0][1] == expected else 'not the top hit'}")


if __name__ == "__main__":
    main()
