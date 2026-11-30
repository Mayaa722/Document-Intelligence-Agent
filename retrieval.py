"""Index prepared PDF chunks in Chroma and retrieve page-linked evidence."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

from chunking import load_chunks_json

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
COLLECTION_NAME = "pdf_chunks_minilm_cosine"
ENCODE_BATCH_SIZE = 32
INDEX_BATCH_SIZE = 128


class Retriever:
    def __init__(self, db_path: Path, *, device: str = "cpu") -> None:
        self._model = SentenceTransformer(EMBEDDING_MODEL, revision=MODEL_REVISION, device=device)
        client = chromadb.PersistentClient(
            path=str(db_path), settings=Settings(anonymized_telemetry=False),
        )
        self._collection = client.get_or_create_collection(
            name=COLLECTION_NAME,
            embedding_function=None,
            configuration={"hnsw": {"space": "cosine"}},
        )

    def index_document(self, prepared: dict) -> str:
        """Index a prepared document and return the ID of that exact snapshot."""
        doc_id = prepared["doc_id"]
        if not isinstance(doc_id, str) or not doc_id:
            raise ValueError("Prepared document must have a non-empty doc_id.")

        passages = []
        for chunk in prepared["chunks"]:
            source_type = chunk.get("source_type") or "text_layer"
            if source_type == "diagram_ocr":
                continue
            text = chunk["text"]
            if not text.strip():
                continue
            if chunk["doc_id"] != doc_id:
                raise ValueError("Every chunk must belong to the prepared document.")
            passages.append({
                "text": text,
                "chunk_id": chunk["chunk_id"],
                "pdf_page_index": chunk["pdf_page_index"],
                "source_type": source_type,
            })
        if not passages:
            raise ValueError("The document has no searchable chunks.")
        if len({passage["chunk_id"] for passage in passages}) != len(passages):
            raise ValueError("The document contains duplicate chunk IDs.")

        snapshot = json.dumps([MODEL_REVISION, doc_id, passages], ensure_ascii=False, sort_keys=True)
        index_id = sha256(snapshot.encode("utf-8")).hexdigest()
        indexed = self._collection.get(where={"index_id": index_id}, include=[], limit=len(passages))
        if len(indexed["ids"]) == len(passages):
            return index_id

        for start in range(0, len(passages), INDEX_BATCH_SIZE):
            batch = passages[start:start + INDEX_BATCH_SIZE]
            texts = [passage["text"] for passage in batch]
            embeddings = self._model.encode(
                texts, batch_size=ENCODE_BATCH_SIZE, normalize_embeddings=True, show_progress_bar=False,
            )
            self._collection.upsert(
                ids=[f"{index_id}:{passage['chunk_id']}" for passage in batch],
                documents=texts,
                embeddings=embeddings,
                metadatas=[{
                    "doc_id": doc_id,
                    "index_id": index_id,
                    "chunk_id": passage["chunk_id"],
                    "pdf_page_index": passage["pdf_page_index"],
                    "source_type": passage["source_type"],
                } for passage in batch],
            )

        return index_id

    def search(self, question: str, *, doc_id: str, index_id: str, top_k: int = 5) -> list[dict]:
        """Rank evidence from the selected document snapshot by cosine similarity."""
        question = question.strip()
        if not question:
            raise ValueError("Enter a question to search.")
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")

        embedding = self._model.encode(
            [question], normalize_embeddings=True, show_progress_bar=False,
        )
        result = self._collection.query(
            query_embeddings=embedding,
            n_results=top_k,
            where={"$and": [{"doc_id": doc_id}, {"index_id": index_id}]},
            include=["documents", "metadatas", "distances"],
        )
        return [
            {
                "text": text,
                "doc_id": metadata["doc_id"],
                "chunk_id": metadata["chunk_id"],
                "pdf_page_index": metadata["pdf_page_index"],
                "source_type": metadata["source_type"],
                "score": 1.0 - distance,
            }
            for text, metadata, distance in zip(
                result["documents"][0], result["metadatas"][0], result["distances"][0], strict=True,
            )
        ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Search PDF chunks using MiniLM and a local Chroma index.")
    parser.add_argument("chunks", type=Path, help="Chunk JSON from prepare_chunks.py.")
    parser.add_argument("question", help="Question to search for.")
    parser.add_argument("--db", required=True, type=Path, help="Directory for the local Chroma index.")
    parser.add_argument("--top-k", type=int, default=5, help="Maximum number of passages to return.")
    args = parser.parse_args()
    try:
        prepared = load_chunks_json(str(args.chunks))
        retriever = Retriever(args.db)
        index_id = retriever.index_document(prepared)
        results = retriever.search(
            args.question, doc_id=prepared["doc_id"], index_id=index_id, top_k=args.top_k,
        )
    except (OSError, KeyError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
