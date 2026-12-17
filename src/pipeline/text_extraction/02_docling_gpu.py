import re
import time
import logging
from pathlib import Path
from typing import List, Dict

import pymupdf
import pdfplumber

try:
    from src.pipeline.text_extraction.schemas import PageFilterResult, ExtractionResult, ExtractedTable
except ModuleNotFoundError:
    from schemas import PageFilterResult, ExtractionResult, ExtractedTable

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def clean_markdown_text(raw_md: str) -> str:
    """Normalizes PDF encoding artifacts, dingbat bullets, spaced callouts, and ## headings."""
    # Fix common PDF smart-quote encoding artifacts
    raw_md = raw_md.replace("ì", '"').replace("î", '"')

    # Fix spaced-out PDF callout headings like 'W A R NI NG' or 'CAUT I O N'
    raw_md = re.sub(r"\bW\s*A\s*R\s*N\s*I\s*N\s*G\b", "WARNING", raw_md)
    raw_md = re.sub(r"\bC\s*A\s*U\s*T\s*I\s*O\s*N\b", "CAUTION", raw_md)

    # Convert standalone dingbat bullet lines (e.g. 'n', '•') into inline '- '
    raw_md = re.sub(r"(?m)^\s*[n•]\s*\n+", "- ", raw_md)
    # Join standalone list markers like '(a)\n' or '(b)\n' onto the same line
    raw_md = re.sub(r"(?m)^(\([a-z0-9]+\))\s*\n+", r"\1 ", raw_md)

    lines = []
    for line in raw_md.splitlines():
        stripped = line.strip()
        alpha_count = sum(1 for c in stripped if c.isalpha())
        if (
            5 <= len(stripped) <= 65
            and alpha_count >= 4
            and stripped.isupper()
            and not stripped.startswith(("|", "#", "<!--"))
            and "&" not in stripped[:4]
        ):
            lines.append(f"## {stripped}")
        else:
            lines.append(line)
    text = re.sub(r"\n{3,}", "\n\n", "\n".join(lines))
    return text.strip()


def _table_to_markdown(rows: List[List[str]]) -> str:
    """Converts a pdfplumber table (list of rows) into clean Markdown."""
    if not rows or len(rows) < 2:
        return ""
    cleaned = [[(cell or "").replace("\n", " ").strip() for cell in row] for row in rows]
    header = "| " + " | ".join(cleaned[0]) + " |"
    sep = "| " + " | ".join(["---"] * len(cleaned[0])) + " |"
    body = ["| " + " | ".join(r) + " |" for r in cleaned[1:]]
    return "\n".join([header, sep] + body)


def _extract_page_column_aware(page: pymupdf.Page, table_bboxes: List[tuple] = None) -> str:
    """Extracts text in reading order, skipping blocks inside bordered tables."""
    mid_x = page.rect.width / 2
    blocks = []
    for b in page.get_text("blocks"):
        if b[6] != 0 or not b[4].strip():
            continue
        if table_bboxes:
            bx0, by0, bx1, by1 = b[:4]
            cx, cy = (bx0 + bx1) / 2, (by0 + by1) / 2
            if any(tx0 <= cx <= tx1 and ty0 <= cy <= ty1 for tx0, ty0, tx1, ty1 in table_bboxes):
                continue
        blocks.append(b)
    if not blocks:
        return ""

    # Detect if page has distinct left and right columns
    left_blocks = [b for b in blocks if b[2] <= mid_x + 15]
    right_blocks = [b for b in blocks if b[0] >= mid_x - 15]

    if left_blocks and right_blocks and (len(left_blocks) + len(right_blocks) >= len(blocks) * 0.8):
        left_sorted = sorted(left_blocks, key=lambda b: b[1])
        right_sorted = sorted(right_blocks, key=lambda b: b[1])
        ordered = left_sorted + right_sorted
    else:
        ordered = sorted(blocks, key=lambda b: (round(b[1] / 10) * 10, b[0]))

    return "\n".join(b[4].strip() for b in ordered)


def extract_with_docling_gpu(
    filter_result: PageFilterResult,
    output_dir: Path = Path("data/extracted_markdown"),
    save_md: bool = True,
    max_pages: int = None,
    **kwargs,
) -> ExtractionResult:
    """
    Extracts structured Markdown and bordered tables using PyMuPDF (column-aware)
    and pdfplumber, preserving physical page markers (<!-- PAGE X -->).
    """
    filtered_pdf = Path(filter_result.filtered_pdf_path)
    if not filtered_pdf.exists():
        raise FileNotFoundError(f"Filtered PDF not found: {filtered_pdf}")

    logger.info(f"Extracting with PyMuPDF + pdfplumber: {filtered_pdf.name}")
    start_time = time.time()

    page_map: Dict[int, int] = filter_result.page_mapping
    sorted_pages = [page_map[k] for k in sorted(page_map.keys())]

    md_pages: List[str] = []
    extracted_tables: List[ExtractedTable] = []
    table_idx = 0

    with pymupdf.open(str(filtered_pdf)) as mupdf_doc, pdfplumber.open(str(filtered_pdf)) as plumber_doc:
        for idx, page in enumerate(mupdf_doc):
            phys_page = sorted_pages[idx] if idx < len(sorted_pages) else (idx + 1)

            # Extract bordered tables via pdfplumber first; only skip PyMuPDF bbox if table is valid (>=2 rows)
            plumber_page = plumber_doc.pages[idx]
            found_tables = plumber_page.find_tables() or []
            table_bboxes = []
            table_mds = []
            for t_obj in found_tables:
                t = t_obj.extract()
                t_md = _table_to_markdown(t)
                if t_md:
                    table_bboxes.append(t_obj.bbox)
                    table_idx += 1
                    table_mds.append(t_md)
                    extracted_tables.append(
                        ExtractedTable(
                            table_id=table_idx,
                            page_numbers=[phys_page],
                            rows=len(t),
                            columns=len(t[0]) if t else 0,
                            markdown=t_md,
                        )
                    )

            page_text = _extract_page_column_aware(page, table_bboxes=table_bboxes)

            page_block = f"<!-- PAGE {phys_page} -->\n{page_text}"
            if table_mds:
                page_block += "\n\n" + "\n\n".join(table_mds)
            md_pages.append(page_block)

    clean_markdown = clean_markdown_text("\n\n".join(md_pages))
    elapsed = time.time() - start_time
    logger.info(f"PyMuPDF + pdfplumber extraction complete in {elapsed:.2f}s ({len(extracted_tables)} tables)")

    doc_name = Path(filter_result.original_pdf_path).name
    if save_md:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        out_path = output_dir / f"{Path(doc_name).stem}.md"
        out_path.write_text(clean_markdown, encoding="utf-8")

    return ExtractionResult(
        document_name=doc_name,
        source_pdf_path=filter_result.original_pdf_path,
        total_original_pages=len(page_map) + len(filter_result.excluded_pages),
        processed_pages=len(page_map),
        excluded_pages=filter_result.excluded_pages,
        review_pages=filter_result.review_pages,
        page_mapping=page_map,
        raw_markdown=clean_markdown,
        clean_markdown=clean_markdown,
        tables=extracted_tables,
        conversion_status="success",
        extraction_time_seconds=round(elapsed, 2),
    )
