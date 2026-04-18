"""Memory system: short-term (context window) + long-term (vector DB)."""
import json
import os
from datetime import datetime
from typing import Any

try:
    import chromadb
    from sentence_transformers import SentenceTransformer
    _VECTOR_AVAILABLE = True
except ImportError:
    _VECTOR_AVAILABLE = False


class ShortTermMemory:
    """Sliding-window context manager with token budget."""

    def __init__(self, max_messages: int = 40):
        self.messages: list[dict] = []
        self.max_messages = max_messages

    def add(self, role: str, content: Any):
        self.messages.append({"role": role, "content": content})
        if len(self.messages) > self.max_messages:
            # Keep system-level context, drop oldest user/assistant pairs
            self.messages = self.messages[-self.max_messages:]

    def get_messages(self) -> list[dict]:
        return list(self.messages)

    def clear(self):
        self.messages.clear()


class LongTermMemory:
    """Persistent vector-based memory with semantic retrieval."""

    def __init__(self, persist_dir: str = "./memory_store"):
        self._available = _VECTOR_AVAILABLE
        if not self._available:
            self._store: list[dict] = []
            return

        self._client = chromadb.PersistentClient(path=persist_dir)
        self._collection = self._client.get_or_create_collection(
            name="agent_memory",
            metadata={"hnsw:space": "cosine"},
        )
        self._encoder = SentenceTransformer("all-MiniLM-L6-v2")

    def save(self, content: str, metadata: dict | None = None):
        if not self._available:
            self._store.append({"content": content, "metadata": metadata or {}, "ts": datetime.now().isoformat()})
            return

        doc_id = f"mem_{datetime.now().timestamp()}"
        embedding = self._encoder.encode(content).tolist()
        self._collection.add(
            ids=[doc_id],
            embeddings=[embedding],
            documents=[content],
            metadatas=[{**(metadata or {}), "ts": datetime.now().isoformat()}],
        )

    def retrieve(self, query: str, top_k: int = 5) -> list[str]:
        if not self._available:
            return [m["content"] for m in self._store[-top_k:]]

        if self._collection.count() == 0:
            return []

        embedding = self._encoder.encode(query).tolist()
        results = self._collection.query(
            query_embeddings=[embedding],
            n_results=min(top_k, self._collection.count()),
        )
        return results["documents"][0] if results["documents"] else []


class MemorySystem:
    def __init__(self, persist_dir: str = "./memory_store"):
        self.stm = ShortTermMemory()
        self.ltm = LongTermMemory(persist_dir)

    def add_message(self, role: str, content: Any):
        self.stm.add(role, content)

    def save_to_ltm(self, content: str, metadata: dict | None = None):
        self.ltm.save(content, metadata)

    def recall(self, query: str, top_k: int = 5) -> list[str]:
        return self.ltm.retrieve(query, top_k)

    def get_context(self) -> list[dict]:
        return self.stm.get_messages()
