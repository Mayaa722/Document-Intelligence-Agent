import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def chunk(page, score, text="some text", chunk_id=None):
    return {"text": text, "doc_id": "doc", "chunk_id": chunk_id or f"c{page}",
            "pdf_page_index": page, "source_type": "text_layer", "score": score}


class FakeRetriever:
    """Returns canned results per query; unknown queries get ``default``."""

    def __init__(self, by_query=None, default=()):
        self.by_query = by_query or {}
        self.default = default
        self.queries = []

    def search(self, question, *, doc_id, index_id, top_k=5):
        self.queries.append(question)
        result = self.by_query.get(question, self.default)
        if isinstance(result, Exception):
            raise result
        return list(result)[:top_k]
