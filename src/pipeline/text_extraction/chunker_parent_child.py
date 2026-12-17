import re
import hashlib
import uuid
import logging
from collections import deque
from typing import List, Dict, Optional, Tuple, Iterator
from pathlib import Path

from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

try:
    from src.pipeline.text_extraction.schemas import (
        Chunk,
        ChunkMetadata,
        ExtractionResult,
        ChunkingResult,
    )
except ModuleNotFoundError:
    from schemas import (
        Chunk,
        ChunkMetadata,
        ExtractionResult,
        ChunkingResult,
    )

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

HEADERS_TO_SPLIT_ON = [
    ("#", "header_1"),
    ("##", "header_2"),
    ("###", "header_3"),
]

UUID_NAMESPACE = uuid.UUID("a28b5770-5f21-4f18-bb28-98e3b79313a2")


def extract_vehicle_info_from_filename(filename: str) -> Tuple[str, str, Optional[str]]:
    """Extracts brand, model, and edition from manual filename."""
    stem = Path(filename).stem.lower()

    if any(k in stem for k in ["hunter", "classic", "bullet", "himalayan", "meteor", "continental", "interceptor", "scram", "shotgun", "bear", "guerrilla", "thunderbird", "goan"]):
        brand = "Royal Enfield"
    elif any(k in stem for k in ["pulsar", "dominar", "platina", "ct100", "avenger"]):
        brand = "Bajaj"
    elif any(k in stem for k in ["duke", "rc", "adventure"]):
        brand = "KTM"
    else:
        brand = "Motorcycle"

    parts = stem.split("_")
    model_parts = []
    edition = None

    for part in parts:
        if part in ["bs4", "bs6", "uce", "abs"]:
            edition = part.upper()
        elif part in ["channel", "single", "dual"]:
            if edition:
                edition = f"{part.title()} {edition}"
            else:
                edition = part.title()
        else:
            model_parts.append(part.capitalize())

    model = " ".join(model_parts) if model_parts else "Unknown Model"
    return brand, model, edition


def find_table_blocks(markdown_text: str) -> List[Tuple[int, int]]:
    """Finds starting and ending character spans of markdown tables."""
    table_pattern = re.compile(
        r"(?:(?:^|\n)\|[^\n]+\|\r?\n\|[-:\s|]+\|\r?\n(?:\|[^\n]+\|\r?\n?)*)",
        re.MULTILINE,
    )
    return [(m.start(), m.end()) for m in table_pattern.finditer(markdown_text)]


def classify_chunk_type(text: str, has_table: bool = False) -> str:
    """Classifies content into domain categories."""
    if has_table:
        return "table"
    lower = text.lower()
    if re.search(r"\b(warning|caution|danger|notice|hazard)\b", lower):
        return "safety"
    if re.search(r"\b(step\s*\d|procedure|first|then|finally|replace|remove|install)\b", lower):
        return "procedure"
    if re.search(r"\b(torque|clearance|pressure|capacity|grade|voltage|watt|spec|mm|psi|rpm)\b", lower):
        return "specification"
    return "general_prose"


def generate_ids(brand: str, model: str, raw_text: str) -> Tuple[str, str]:
    """Computes deterministic SHA-256 and UUIDv5."""
    hash_payload = f"{brand}::{model}::{raw_text.strip()}".encode("utf-8")
    chunk_hash = hashlib.sha256(hash_payload).hexdigest()
    point_id = str(uuid.uuid5(UUID_NAMESPACE, chunk_hash))
    return chunk_hash, point_id


def chunk_parent_child(
    extraction_result: ExtractionResult,
    parent_token_size: int = 1200,
    child_token_size: int = 300,
    child_overlap: int = 60,
) -> ChunkingResult:
    """
    Advanced Parent-Child Hierarchical Chunking:
    1. Parent Pass: Semantic sections (#, ##) preserved up to parent_token_size (spans across continuous pages).
    2. Child Pass: Generates compact child chunks (300 tokens) with 60-token overlap for sharp vector search.
    3. Cross-Page Continuity: Every child holds full 'parent_text' and complete 'parent_page_span' (e.g. [103, 104]).
    4. Table Preservation: Tables remain 100% intact as both Parent and Child.
    """
    brand, model, edition = extract_vehicle_info_from_filename(extraction_result.document_name)
    markdown_text = extraction_result.clean_markdown

    header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=HEADERS_TO_SPLIT_ON,
        strip_headers=False,
    )
    header_docs = header_splitter.split_text(markdown_text)

    # Attach WARNING / CAUTION / NOTE / NOTICE / PRECAUTIONS blocks to their adjacent procedure/section
    CALLOUT_HEADINGS = {"warning", "caution", "note", "notice", "precautions"}
    merged_docs = []
    pending_prefix = []

    for doc in header_docs:
        h = (doc.metadata.get("header_3") or doc.metadata.get("header_2") or doc.metadata.get("header_1") or "").strip().rstrip(":").lower()
        if h in CALLOUT_HEADINGS:
            if merged_docs:
                merged_docs[-1].page_content = merged_docs[-1].page_content.rstrip() + "\n\n" + doc.page_content.strip()
            else:
                pending_prefix.append(doc.page_content.strip())
        else:
            if pending_prefix:
                doc.page_content = "\n\n".join(pending_prefix) + "\n\n" + doc.page_content.strip()
                pending_prefix.clear()
            merged_docs.append(doc)

    if pending_prefix:
        merged_docs.extend(header_docs[:len(pending_prefix)])
    header_docs = merged_docs

    # Child splitter for generating sharp retrieval vectors
    child_splitter = RecursiveCharacterTextSplitter(
        chunk_size=child_token_size * 4,
        chunk_overlap=child_overlap * 4,
        separators=["\n\n", "\n", ". ", "; ", " ", ""],
    )

    child_chunks: List[Chunk] = []
    parent_count = 0
    table_count = 0
    last_known_page: Optional[int] = None

    for doc_idx, doc in enumerate(header_docs, start=1):
        parent_raw = doc.page_content.strip()
        if not parent_raw:
            continue

        # Extract physical page numbers from <!-- PAGE X --> markers and strip markers.
        # Carry forward last_known_page for subsequent header sections on the same page.
        page_matches = [int(p) for p in re.findall(r"<!--\s*PAGE\s+(\d+)\s*-->", parent_raw)]
        if page_matches:
            parent_page_span = sorted(set(page_matches))
            last_known_page = parent_page_span[-1]
        elif last_known_page is not None:
            parent_page_span = [last_known_page]
        else:
            parent_page_span = []
        parent_raw = re.sub(r"<!--\s*PAGE\s+\d+\s*-->\s*", "", parent_raw).strip()
        if not parent_raw:
            continue

        section_h1 = doc.metadata.get("header_1", "")
        section_h2 = doc.metadata.get("header_2", "")
        section_h3 = doc.metadata.get("header_3", "")

        main_section = section_h1 or section_h2 or "GENERAL"
        sub_section = section_h3 or (section_h2 if section_h1 else None)

        section_path = main_section
        if sub_section and sub_section != main_section:
            section_path += f" > {sub_section}"

        breadcrumb = f"[Vehicle: {brand} {model} {edition or ''} | Section: {section_path}]".strip()

        # Check for tables
        table_spans = find_table_blocks(parent_raw)
        has_table = len(table_spans) > 0
        parent_token_count = max(1, len(parent_raw) // 4)

        # Compute deterministic Parent ID
        parent_hash, parent_id = generate_ids(brand, model, f"PARENT::{extraction_result.document_name}::{doc_idx}::{parent_raw[:100]}")
        parent_count += 1

        # CASE 1: Table or compact section fits wholly as single parent-child unit
        if has_table or parent_token_count <= child_token_size:
            if has_table:
                # Build clean text summary for embedding (strip markdown pipes/dashes) while keeping raw table in payload
                clean_lines = [
                    " ".join(cell.strip() for cell in line.split("|") if cell.strip())
                    for line in parent_raw.splitlines()
                    if not re.match(r"^\s*\|?[-:\s|]+\|?\s*$", line)
                ]
                embed_body = " | ".join(l for l in clean_lines if l)
                full_child_text = f"{breadcrumb}\n\nTable Summary: {embed_body}"
            else:
                full_child_text = f"{breadcrumb}\n\n{parent_raw}"
            c_type = classify_chunk_type(parent_raw, has_table=has_table)
            c_hash, p_id = generate_ids(brand, model, full_child_text)

            meta = ChunkMetadata(
                brand=brand,
                model=model,
                edition=edition,
                manual_name=extraction_result.document_name,
                section_title=main_section,
                sub_section_title=sub_section,
                page_numbers=parent_page_span,
                chunk_type=c_type,
                has_table=has_table,
                breadcrumb=breadcrumb,
                parent_id=parent_id,
                parent_text=parent_raw,
                parent_page_span=parent_page_span,
                is_parent=False,
            )

            child_chunks.append(
                Chunk(
                    chunk_id=c_hash,
                    point_id=p_id,
                    text=full_child_text,
                    raw_text=parent_raw,
                    token_estimate=max(1, len(full_child_text) // 4),
                    word_count=len(full_child_text.split()),
                    metadata=meta,
                )
            )
            if has_table:
                table_count += 1

        # CASE 2: Multi-Page Long Section -> Subdivide into small Child vectors pointing to full Parent
        else:
            sub_texts = [s.strip() for s in child_splitter.split_text(parent_raw) if s.strip()]
            for sub in sub_texts:
                full_child_text = f"{breadcrumb}\n\n{sub}"
                c_type = classify_chunk_type(sub, has_table=False)
                c_hash, p_id = generate_ids(brand, model, full_child_text)

                meta = ChunkMetadata(
                    brand=brand,
                    model=model,
                    edition=edition,
                    manual_name=extraction_result.document_name,
                    section_title=main_section,
                    sub_section_title=sub_section,
                    page_numbers=parent_page_span,
                    chunk_type=c_type,
                    has_table=False,
                    breadcrumb=breadcrumb,
                    parent_id=parent_id,
                    parent_text=parent_raw, # Full surrounding section spanning continuous pages!
                    parent_page_span=parent_page_span,
                    is_parent=False,
                )

                child_chunks.append(
                    Chunk(
                        chunk_id=c_hash,
                        point_id=p_id,
                        text=full_child_text,
                        raw_text=sub,
                        token_estimate=max(1, len(full_child_text) // 4),
                        word_count=len(full_child_text.split()),
                        metadata=meta,
                    )
                )

    unique_hashes = len({c.chunk_id for c in child_chunks})
    logger.info(
        f"Parent-Child Chunking Complete for {extraction_result.document_name}: "
        f"{parent_count} Parents created -> {len(child_chunks)} Children embedded (Unique: {unique_hashes})"
    )

    return ChunkingResult(
        document_name=extraction_result.document_name,
        total_chunks=len(child_chunks),
        total_table_chunks=table_count,
        total_prose_chunks=len(child_chunks) - table_count,
        unique_hashes=unique_hashes,
        chunks=child_chunks,
    )
