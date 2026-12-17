import sys
import re
import json
import logging
import tempfile
from pathlib import Path
from pypdf import PdfReader, PdfWriter

from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import (
    PdfPipelineOptions,
    LayoutObjectDetectionOptions,
    TableFormerMode,
)
from docling.datamodel.object_detection_engine_options import (
    OnnxRuntimeObjectDetectionEngineOptions,
)
from docling.datamodel.accelerator_options import AcceleratorOptions, AcceleratorDevice

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

def clean_markdown_artifacts(md_text: str) -> str:
    """Removes image tags, image markdown links, and dealer/personal info blocks."""
    # 1. Remove <!-- image --> placeholders and markdown image links ![...](...)
    cleaned = re.sub(r"<!--\s*image\s*-->", "", md_text, flags=re.IGNORECASE)
    cleaned = re.sub(r"!\[.*?\]\(.*?\)", "", cleaned)

    # 2. Remove 'PERSONAL AND MOTORCYCLE INFORMATION' block if any remnant exists
    cleaned = re.sub(
        r"##\s*PERSONAL AND MOTORCYCLE INFORMATION.*?(?=##|\Z)",
        "",
        cleaned,
        flags=re.DOTALL | re.IGNORECASE,
    )

    # 3. Clean consecutive empty lines
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()

def extract_manual(
    pdf_path: str,
    output_md_path: str,
    pages_to_extract: list[int] = None,
    num_threads: int = 8,
):
    pdf_file = Path(pdf_path).resolve()
    if not pdf_file.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_file}")

    out_file = Path(output_md_path).resolve()
    out_file.parent.mkdir(parents=True, exist_ok=True)

    # Default to 20 content pages skipping page 7 (PERSONAL INFO)
    # 1-indexed pages: 6, then 8 to 27
    if pages_to_extract is None:
        pages_to_extract = [6] + list(range(8, 28))

    # Slice PDF to temp file so Docling processes only the desired pages
    reader = PdfReader(str(pdf_file))
    writer = PdfWriter()
    for p in pages_to_extract:
        # pypdf is 0-indexed
        if p - 1 < len(reader.pages):
            writer.add_page(reader.pages[p - 1])

    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp_pdf:
        tmp_pdf_path = tmp_pdf.name
        writer.write(tmp_pdf)

    try:
        # 1. Heron Layout Detection on GPU via ONNX Runtime CUDA
        layout_options = LayoutObjectDetectionOptions.from_preset(
            "layout_heron_default",
            engine_options=OnnxRuntimeObjectDetectionEngineOptions(
                providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
            ),
        )

        # 2. Pipeline setup: No images generated, TableFormer on CPU
        pipeline_options = PdfPipelineOptions()
        pipeline_options.layout_options = layout_options
        pipeline_options.accelerator_options = AcceleratorOptions(
            num_threads=num_threads,
            device=AcceleratorDevice.CPU,
        )
        pipeline_options.do_ocr = False
        pipeline_options.do_table_structure = True
        pipeline_options.table_structure_options.mode = TableFormerMode.FAST
        pipeline_options.generate_page_images = False
        pipeline_options.generate_picture_images = False
        pipeline_options.generate_table_images = False

        converter = DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
            }
        )

        logging.info(f"Extracting {len(pages_to_extract)} content pages from {pdf_file.name}...")
        doc = converter.convert(tmp_pdf_path)

        # Post-clean Markdown
        raw_markdown = doc.document.export_to_markdown()
        cleaned_markdown = clean_markdown_artifacts(raw_markdown)
        out_file.write_text(cleaned_markdown, encoding="utf-8")

        meta = {
            "source": str(pdf_file),
            "pages_extracted": pages_to_extract,
            "total_extracted_pages": len(doc.document.pages),
            "num_tables": len(doc.document.tables),
            "output_path": str(out_file),
        }
        print(f"__RESULT__={json.dumps(meta)}")

    finally:
        Path(tmp_pdf_path).unlink(missing_ok=True)

if __name__ == "__main__":
    pdf_in = sys.argv[1] if len(sys.argv) > 1 else "/mnt/HDD/Agentic Ai Projects/Vehicle Intelligence System/data/raw_manuals/royal_enfield/hunter_350_bs6.pdf"
    md_out = sys.argv[2] if len(sys.argv) > 2 else "/mnt/HDD/Agentic Ai Projects/Vehicle Intelligence System/data/processed_markdowns/hunter_350_bs6.md"

    extract_manual(pdf_in, md_out)
