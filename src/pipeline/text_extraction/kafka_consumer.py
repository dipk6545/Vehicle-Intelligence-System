import json
import logging
from importlib import import_module
from typing import Optional

from kafka import KafkaConsumer

try:
    from src.pipeline.text_extraction.schemas import ChunkingResult
    QdrantParentChildIngestor = import_module("src.pipeline.text_extraction.06_qdrant_parent_child_ingest").QdrantParentChildIngestor
except ModuleNotFoundError:
    from schemas import ChunkingResult
    QdrantParentChildIngestor = import_module("06_qdrant_parent_child_ingest").QdrantParentChildIngestor

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

DEFAULT_TOPIC = "vehicle_chunks"
DEFAULT_BOOTSTRAP = "localhost:9092"


def consume_and_ingest_from_kafka(
    topic: str = DEFAULT_TOPIC,
    bootstrap_servers: str = DEFAULT_BOOTSTRAP,
    group_id: str = "qdrant-parent-child-ingestor",
    max_messages: Optional[int] = None,
):
    """Consumes ChunkingResult messages from Kafka and upserts them into Qdrant."""
    consumer = KafkaConsumer(
        topic,
        bootstrap_servers=bootstrap_servers,
        group_id=group_id,
        auto_offset_reset="earliest",
        value_deserializer=lambda m: json.loads(m.decode("utf-8")),
    )
    ingestor = QdrantParentChildIngestor()
    processed = 0

    logger.info(f"Listening on Kafka topic '{topic}'...")
    for msg in consumer:
        chunk_result = ChunkingResult(**msg.value)
        ingestor.ingest(chunk_result)
        processed += 1
        if max_messages and processed >= max_messages:
            break

    consumer.close()
    logger.info(f"Kafka consumer finished. Processed {processed} documents.")


if __name__ == "__main__":
    consume_and_ingest_from_kafka()
