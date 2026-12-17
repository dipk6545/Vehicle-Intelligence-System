import os
import json
import time
import math
import logging
import urllib.request
from itertools import cycle
from typing import List, Optional

from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.http import models

try:
    from src.pipeline.text_extraction.schemas import Chunk, ChunkingResult
except ModuleNotFoundError:
    from schemas import Chunk, ChunkingResult

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Dedicated collection for Parent-Child RAG
COLLECTION_NAME = "vehicle_manuals_parent_child"
VECTOR_DIM = 768
MODEL_NAME = "gemini-embedding-2"
QDRANT_HOST = "localhost"
QDRANT_PORT = 6333


def load_gemini_keys() -> List[str]:
    """Loads all available Gemini API keys from environment for round-robin rotation."""
    keys = [
        os.getenv(k)
        for k in ["GEMINI_API_KEY_1", "GEMINI_API_KEY_2", "GEMINI_API_KEY_3", "GEMINI_API_KEY_4", "GEMINI_API_KEY"]
    ]
    unique_keys = list(dict.fromkeys(k for k in keys if k))
    if not unique_keys:
        raise RuntimeError("No GEMINI_API_KEY found in environment/.env")
    return unique_keys


def l2_normalize(vec: List[float]) -> List[float]:
    """L2-normalizes an embedding vector for Matryoshka cosine similarity."""
    norm = math.sqrt(sum(x * x for x in vec))
    return [x / norm for x in vec] if norm > 0 else vec


def embed_batch_gemini(
    texts: List[str],
    key_cycle,
    model_name: str = MODEL_NAME,
    dim: int = VECTOR_DIM,
    max_retries: int = 12,
) -> List[List[float]]:
    """Embeds a batch of texts using Gemini batchEmbedContents with round-robin keys & 429 retry."""
    for attempt in range(max_retries):
        api_key = next(key_cycle)
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:batchEmbedContents?key={api_key}"
        requests_payload = [
            {
                "model": f"models/{model_name}",
                "content": {"parts": [{"text": t}]},
                "taskType": "RETRIEVAL_DOCUMENT",
                "outputDimensionality": dim,
            }
            for t in texts
        ]
        req = urllib.request.Request(
            url,
            headers={"Content-Type": "application/json"},
            data=json.dumps({"requests": requests_payload}).encode("utf-8"),
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                time.sleep(4.0)
                return [l2_normalize(item["values"]) for item in data["embeddings"]]
        except urllib.error.HTTPError as e:
            if e.code == 429 and attempt < max_retries - 1:
                wait = min(60, 2 ** attempt)
                logger.warning(f"Gemini 429 rate limit; rotating key & retrying in {wait}s...")
                time.sleep(wait)
                continue
            raise


class QdrantParentChildIngestor:
    """
    Ingests Child chunks (with parent_text & parent_page_span payload) into
    the dedicated 'vehicle_manuals_parent_child' Qdrant collection using Gemini Embedding 2 (768-dim).
    """

    def __init__(
        self,
        collection_name: str = COLLECTION_NAME,
        model_name: str = MODEL_NAME,
        host: str = QDRANT_HOST,
        port: int = QDRANT_PORT,
        batch_size: int = 10,
    ):
        self.collection_name = collection_name
        self.model_name = model_name
        self.batch_size = batch_size
        self.gemini_keys = load_gemini_keys()
        self.key_cycle = cycle(self.gemini_keys)

        logger.info(f"Connecting to Qdrant at {host}:{port} (Gemini '{model_name}', {VECTOR_DIM}-dim, {len(self.gemini_keys)} keys)...")
        self.client = QdrantClient(host=host, port=port, timeout=30.0)
        self._ensure_collection_exists()

    def _ensure_collection_exists(self):
        collections = [c.name for c in self.client.get_collections().collections]
        if self.collection_name not in collections:
            logger.info(f"Creating Qdrant collection '{self.collection_name}' ({VECTOR_DIM}-dim)...")
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=models.VectorParams(
                    size=VECTOR_DIM,
                    distance=models.Distance.COSINE,
                ),
            )
            for field in ["model", "edition", "brand", "manual_name", "section_title"]:
                self.client.create_payload_index(
                    collection_name=self.collection_name,
                    field_name=field,
                    field_schema=models.PayloadSchemaType.KEYWORD,
                )

    def ingest(self, chunking_result: ChunkingResult) -> int:
        chunks = chunking_result.chunks
        if not chunks:
            return 0

        total_upserted = 0
        for i in range(0, len(chunks), self.batch_size):
            batch = chunks[i : i + self.batch_size]
            texts = [c.text for c in batch]
            vectors = embed_batch_gemini(texts, self.key_cycle, model_name=self.model_name, dim=VECTOR_DIM)

            points = [
                models.PointStruct(
                    id=c.point_id,
                    vector=vec,
                    payload={
                        **c.metadata.model_dump(),
                        "raw_text": c.raw_text,
                        "chunk_hash": c.chunk_id,
                        "token_estimate": c.token_estimate,
                        "word_count": c.word_count,
                    },
                )
                for c, vec in zip(batch, vectors)
            ]
            self.client.upsert(collection_name=self.collection_name, points=points)
            total_upserted += len(points)

        logger.info(f"Upserted {total_upserted} child points for {chunking_result.document_name}")
        return total_upserted


def ingest_parent_child_to_qdrant(chunking_result: ChunkingResult) -> dict:
    """Convenience wrapper used by orchestrator_parent_child.py."""
    ingestor = QdrantParentChildIngestor()
    count = ingestor.ingest(chunking_result)
    return {"total": count, "inserted": count, "skipped": 0}
