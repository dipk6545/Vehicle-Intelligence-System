import json
import logging
from kafka import KafkaProducer

try:
    from src.pipeline.text_extraction.schemas import ChunkingResult
except ModuleNotFoundError:
    from schemas import ChunkingResult

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

DEFAULT_TOPIC = "vehicle_chunks"
DEFAULT_BOOTSTRAP = "localhost:9092"


def publish_chunks_to_kafka(
    chunking_result: ChunkingResult,
    topic: str = DEFAULT_TOPIC,
    bootstrap_servers: str = DEFAULT_BOOTSTRAP,
) -> dict:
    """Publishes a ChunkingResult payload to a Kafka topic."""
    producer = KafkaProducer(
        bootstrap_servers=bootstrap_servers,
        value_serializer=lambda v: json.dumps(v).encode("utf-8"),
    )
    payload = chunking_result.model_dump()
    producer.send(topic, value=payload)
    producer.flush()
    producer.close()
    count = len(chunking_result.chunks)
    logger.info(f"Published {count} chunks for {chunking_result.document_name} to Kafka topic '{topic}'")
    return {"total": count, "inserted": count, "skipped": 0}
