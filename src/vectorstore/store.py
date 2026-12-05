import chromadb
import logging
from pathlib import Path
from collections.abc import Sequence

from src.config import settings
from src.embeddings import EmbeddingClient

logger = logging.getLogger(__name__)


class VectorStore:
    def __init__(
        self,
        persist_directory: str | Path,
        collection_name: str,
        embedding_client: EmbeddingClient,
    ) -> None:
        self._client = chromadb.PersistentClient(path=str(persist_directory))
        self.collection_name = collection_name
        self.embedding_client = embedding_client
        
    def _collection(self):
        return self._client.get_or_create_collection(
            name=self.collection_name
        )

    def ingest(
        self,
        embeddings: list[list[float]],
        metadatas: list[dict],
        ids: list[str],
        documents: list[str],
    ) -> None:
        collection = self._collection()
        collection.upsert(
            embeddings=embeddings,
            metadatas=metadatas,
            ids=ids,
            documents=documents,
        )

    def retrieve(self, query: str, k: int = settings.VECTORSTORE_RETRIEVER_TOP_K) -> list[dict]:
        collection = self._collection()
        query_embedding = self.embedding_client.embed_contents([query])
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=k,
            include=["documents", "embeddings", "metadatas", "distances"],
        )

        return [
            {
                "id": result_id,
                "metadata": metadata,
                "document": document,
                "embedding": embedding,
                "distances": distance,
            }
            for result_id, metadata, document, embedding, distance in zip(
                results["ids"][0],
                results["metadatas"][0],
                results["documents"][0],
                results["embeddings"][0],
                results["distances"][0]
            )
        ] if results else []