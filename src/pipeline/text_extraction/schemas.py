from typing import List, Dict, Optional, Any
from pydantic import BaseModel, Field
from datetime import datetime


# ============================================================
# 1. PAGE FILTERING SCHEMAS
# ============================================================

class PageDecision(BaseModel):
    """Audit record for every page analyzed in the raw PDF."""
    original_pdf_page: int = Field(..., description="1-indexed page number in the original PDF")
    classification: str = Field(..., description="Classification category: keep, exclude_personal_info, etc.")
    reason: Optional[str] = Field(None, description="Detailed explanation if excluded or flagged for review")


class PageFilterResult(BaseModel):
    """Output contract from Step 1 (01_page_filter.py)."""
    original_pdf_path: str
    filtered_pdf_path: str
    total_original_pages: int
    kept_pages: List[int]
    excluded_pages: List[int]
    review_pages: List[int]
    page_decisions: List[PageDecision]
    page_mapping: Dict[int, int] = Field(
        ...,
        description="Maps filtered PDF page index (1-indexed) back to original PDF page index"
    )


# ============================================================
# 2. TABLE EXTRACTION SCHEMAS
# ============================================================

class TableCell(BaseModel):
    """Represents a single cell within an extracted table."""
    text: str
    row: int
    column: int
    row_span: int = 1
    col_span: int = 1
    column_header: bool = False
    row_header: bool = False


class ExtractedTable(BaseModel):
    """Structured table representation with exact physical page provenance."""
    table_id: int
    source_pdf_pages: List[int] = Field(
        default_factory=list,
        description="Original 1-indexed PDF page(s) where this table appears"
    )
    rows: int
    columns: int
    cells: List[TableCell] = Field(
        default_factory=list,
        description="Optional cell-level breakdown if needed"
    )
    markdown: str = Field(..., description="Clean GitHub-flavored markdown table string")


# ============================================================
# 3. EXTRACTION RESULT SCHEMA (CONTRACT BETWEEN DOCLING & CHUNKER)
# ============================================================

class ExtractionResult(BaseModel):
    """Complete output contract from Step 2 (02_docling_gpu.py)."""
    document_name: str
    source_pdf_path: str
    total_original_pages: int
    processed_pages: int
    excluded_pages: List[int]
    review_pages: List[int]
    page_mapping: Dict[int, int]
    raw_markdown: str
    clean_markdown: str
    tables: List[ExtractedTable]
    conversion_status: str
    conversion_errors: List[str] = Field(default_factory=list)
    extraction_time_seconds: float
    timestamp: str = Field(default_factory=lambda: datetime.utcnow().isoformat())


# ============================================================
# 4. CHUNKING & HASHING SCHEMAS
# ============================================================

class ChunkMetadata(BaseModel):
    """Rich domain metadata attached to every chunk for vector search & filtering."""
    brand: str = Field(..., description="e.g. Royal Enfield, Bajaj, KTM")
    model: str = Field(..., description="e.g. Hunter 350, Pulsar NS200")
    edition: Optional[str] = Field(None, description="e.g. BS6, 2023")
    manual_name: str
    section_title: str = Field(default="GENERAL", description="Top-level Markdown section (e.g. TECHNICAL SPECIFICATIONS)")
    sub_section_title: Optional[str] = Field(None, description="Sub-heading (e.g. Tyre Size & Pressure)")
    page_numbers: List[int] = Field(default_factory=list, description="Original PDF page numbers covered by this chunk")
    chunk_type: str = Field(..., description="Classification: 'table', 'specification', 'procedure', 'general_prose'")
    has_table: bool = False
    breadcrumb: str = Field(..., description="Injected context header: [Brand | Model | Section > Sub-section]")
    
    # Parent-Child Hierarchical Fields
    parent_id: Optional[str] = Field(None, description="Deterministic ID of parent context block")
    parent_text: Optional[str] = Field(None, description="Complete surrounding parent section text spanning multiple pages")
    parent_page_span: List[int] = Field(default_factory=list, description="Full page range of parent section (e.g. [103, 104])")
    is_parent: bool = Field(default=False, description="True if this chunk represents a full parent context block")


class Chunk(BaseModel):
    """Final, production-ready chunk contract ready for embedding & vector indexing."""
    chunk_id: str = Field(..., description="Deterministic SHA-256 hash string")
    point_id: str = Field(..., description="Deterministic UUIDv5 compatible with Qdrant primary key")
    text: str = Field(..., description="Actual text content including prepended breadcrumb")
    raw_text: str = Field(..., description="Text content without prepended breadcrumb")
    token_estimate: int = Field(..., description="Estimated token count (~chars / 4)")
    word_count: int
    metadata: ChunkMetadata


class ChunkingResult(BaseModel):
    """Complete output contract from Step 3 & 4 (chunker + hasher)."""
    document_name: str
    total_chunks: int
    total_table_chunks: int
    total_prose_chunks: int
    unique_hashes: int
    chunks: List[Chunk]
    timestamp: str = Field(default_factory=lambda: datetime.utcnow().isoformat())
