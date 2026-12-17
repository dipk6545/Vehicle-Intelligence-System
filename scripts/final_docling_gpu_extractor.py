import re
import json
import time
import gc
import torch
import pymupdf

from pathlib import Path

from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.base_models import InputFormat
from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode


# ============================================================
# CONFIGURATION
# ============================================================

PDF = Path(
    "/mnt/HDD/Agentic Ai Projects/Vehicle Intelligence System/"
    "data/raw_manuals/royal_enfield/hunter_350_bs6.pdf"
)

OUT_DIR = Path(
    "/mnt/HDD/Agentic Ai Projects/Vehicle Intelligence System/"
    "data/processed_markdowns"
)

OUT_DIR.mkdir(parents=True, exist_ok=True)

MD_FILE = OUT_DIR / f"{PDF.stem}.md"
JSON_FILE = OUT_DIR / f"{PDF.stem}.json"
TEMP_PDF = OUT_DIR / f"{PDF.stem}_filtered_temp.pdf"

# Table settings
TABLE_MODE = TableFormerMode.ACCURATE
CELL_MATCHING = False

# Your GTX 1060
GPU_THREADS = 4

# ============================================================
# PAGE FILTERING
# ============================================================

EXCLUDE_PATTERNS = {
    "personal_information": [
        r"PERSONAL\s+AND\s+MOTORCYCLE\s+INFORMATION",
        r"OWNER'?S?\s+PERSONAL\s+INFORMATION",
    ],
    "service_record": [
        r"SERVICE\s*/?\s*MAINTENANCE\s+RECORD",
        r"RECORD\s+OF\s+SERVICES",
        r"SERVICE\s+HISTORY\s+RECORD",
    ],
}

def page_text(page):
    return page.get_text("text", sort=True).strip()


def classify_page(page, page_number, total_pages):
    """
    Exclude only pages with a matching heading near the top.
    Do not exclude a contents page just because it mentions
    a section title.
    """

    text = page_text(page)
    lines = [x.strip() for x in text.splitlines() if x.strip()]

    if not lines:
        return "review_blank_or_image_only"

    height = page.rect.height
    top_text = []

    for block in page.get_text("dict")["blocks"]:
        if "lines" not in block:
            continue

        if block["bbox"][1] <= height * 0.30:
            for line in block["lines"]:
                value = "".join(
                    span["text"] for span in line["spans"]
                ).strip()

                if value:
                    top_text.append(value)

    top = " ".join(top_text)
    normalized = re.sub(r"\s+", " ", top).upper()

    for category, patterns in EXCLUDE_PATTERNS.items():
        for pattern in patterns:
            if re.search(pattern, normalized, re.I):
                return f"exclude_{category}"

    # Exclude a dedicated notes page, not a page that merely
    # contains the word "notes" in its body.
    if len(lines) <= 3 and re.fullmatch(
        r"NOTES?[\s:.-]*",
        " ".join(lines),
        re.I,
    ):
        return "exclude_notes"

    # Last pages with little text and embedded images are
    # candidates for manual review, not automatic deletion.
    if page_number > total_pages - 5:
        images = page.get_images(full=True)
        if len(text) < 100 and images:
            return "review_image_page"

    return "keep"


# ============================================================
# 1. VALIDATE AND FILTER PDF
# ============================================================

if not PDF.exists():
    raise FileNotFoundError(PDF)

print("Scanning PDF...")

page_decisions = []
kept_pages = []
excluded_pages = []
review_pages = []

with pymupdf.open(PDF) as source:

    total_pages = len(source)

    for index, page in enumerate(source):

        number = index + 1
        category = classify_page(page, number, total_pages)

        decision = {
            "original_pdf_page": number,
            "classification": category,
        }

        page_decisions.append(decision)

        if category.startswith("exclude_"):
            excluded_pages.append(number)

        else:
            kept_pages.append(number)

            if category.startswith("review_"):
                review_pages.append(number)

    if not kept_pages:
        raise RuntimeError("No pages remain after filtering.")

    # Create one filtered PDF.
    with pymupdf.open() as filtered:

        for number in kept_pages:
            filtered.insert_pdf(
                source,
                from_page=number - 1,
                to_page=number - 1,
            )

        filtered.save(TEMP_PDF)

# Map Docling's filtered page numbers to original PDF pages.
page_mapping = {
    new: original
    for new, original in enumerate(kept_pages, start=1)
}

print("Original pages:", total_pages)
print("Excluded pages:", excluded_pages)
print("Pages retained:", len(kept_pages))
print("Pages needing review:", review_pages)


# ============================================================
# 2. GPU VERIFICATION
# ============================================================

if not torch.cuda.is_available():
    raise RuntimeError("CUDA is unavailable.")

print("\nGPU:", torch.cuda.get_device_name(0))
print("PyTorch:", torch.__version__)
print("CUDA:", torch.version.cuda)

test = torch.randn(512, 512, device="cuda")
torch.cuda.synchronize()
del test
torch.cuda.empty_cache()

print("CUDA test: SUCCESS")


# ============================================================
# 3. DOCLING CONFIGURATION
# ============================================================

options = PdfPipelineOptions()

options.accelerator_options = AcceleratorOptions(
    device=AcceleratorDevice.CUDA,
    num_threads=GPU_THREADS,
    cuda_use_flash_attention2=False,
)

# Digital PDF
options.do_ocr = False

# Table extraction
options.do_table_structure = True
options.table_structure_options.mode = TABLE_MODE
options.table_structure_options.do_cell_matching = CELL_MATCHING

# Avoid dense-vector separator warnings
options.use_reading_order_separators = False

# No images needed
options.generate_page_images = False
options.generate_picture_images = False
options.generate_table_images = False

# ============================================================
# 4. SINGLE DOCUMENT CONVERSION
# ============================================================

converter = DocumentConverter(
    format_options={
        InputFormat.PDF: PdfFormatOption(
            pipeline_options=options
        )
    }
)

print("\nStarting Docling GPU conversion...")
start = time.time()

try:

    result = converter.convert(str(TEMP_PDF))
    torch.cuda.synchronize()

    doc = result.document

    if doc is None:
        raise RuntimeError("Docling returned no document.")

    print("Conversion status:", result.status)

    # ========================================================
    # 5. MARKDOWN EXPORT
    # ========================================================

    markdown = doc.export_to_markdown()

    markdown = re.sub(
        r"<!--\s*image\s*-->",
        "",
        markdown,
        flags=re.I,
    )

    markdown = re.sub(
        r"!\[[^\]]*\]\([^)]*\)",
        "",
        markdown,
    )

    markdown = re.sub(r"\n{3,}", "\n\n", markdown).strip()

    MD_FILE.write_text(markdown, encoding="utf-8")

    # ========================================================
    # 6. STRUCTURED TABLE EXPORT
    # ========================================================

    tables = []

    for index, table in enumerate(doc.tables, start=1):

        original_pages = sorted({
            page_mapping[p.page_no]
            for p in (table.prov or [])
            if p.page_no in page_mapping
        })

        data = table.data

        cells = [
            {
                "text": cell.text,
                "row": cell.start_row_offset_idx,
                "column": cell.start_col_offset_idx,
                "row_span": cell.row_span,
                "col_span": cell.col_span,
                "column_header": cell.column_header,
                "row_header": cell.row_header,
            }
            for cell in data.table_cells
        ]

        try:
            table_md = table.export_to_markdown(doc=doc)
        except Exception:
            table_md = ""

        tables.append({
            "table_id": index,
            "source_pdf_pages": original_pages,
            "rows": data.num_rows,
            "columns": data.num_cols,
            "cells": cells,
            "markdown": table_md,
        })

    # ========================================================
    # 7. ONE STRUCTURED JSON
    # ========================================================

    output = {
        "document": PDF.name,
        "total_original_pages": total_pages,
        "processed_pages": len(kept_pages),
        "excluded_pages": excluded_pages,
        "review_pages": review_pages,
        "page_decisions": page_decisions,
        "page_mapping": page_mapping,
        "tables": tables,
        "markdown": markdown,
        "conversion_status": str(result.status),
        "conversion_errors": [
            str(error) for error in result.errors
        ],
    }

    JSON_FILE.write_text(
        json.dumps(output, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    if not markdown:
        raise RuntimeError("Markdown output is empty.")

    if not JSON_FILE.exists():
        raise RuntimeError("JSON output was not created.")

finally:

    TEMP_PDF.unlink(missing_ok=True)
    gc.collect()
    torch.cuda.empty_cache()


# ============================================================
# 8. FINAL REPORT
# ============================================================

print("\n" + "=" * 55)
print("EXTRACTION COMPLETE")
print("=" * 55)

print("Original pages:", total_pages)
print("Processed pages:", len(kept_pages))
print("Excluded pages:", excluded_pages)
print("Review pages:", review_pages)
print("Tables:", len(tables))
print("Markdown characters:", len(markdown))
print("Conversion errors:", len(output["conversion_errors"]))
print("Processing time:", round(time.time() - start, 2), "seconds")

print("\nOUTPUT FILES")
print("Markdown:", MD_FILE)
print("JSON:", JSON_FILE)

print("\nMARKDOWN PREVIEW")
print(markdown[:1200])

del result, doc, converter
gc.collect()
torch.cuda.empty_cache()

print("\nDone!")
