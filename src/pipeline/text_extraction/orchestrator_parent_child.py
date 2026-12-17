import os
import sys
from pathlib import Path

# Configure NVIDIA CUDA library paths
NVIDIA_BASE = Path(sys.prefix) / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages" / "nvidia"
if NVIDIA_BASE.exists():
    cu_paths = [
        str(NVIDIA_BASE / "cu13" / "lib"),
        str(NVIDIA_BASE / "cublas" / "lib"),
        str(NVIDIA_BASE / "cudnn" / "lib"),
        str(NVIDIA_BASE / "cuda_runtime" / "lib"),
    ]
    existing_ld = os.environ.get("LD_LIBRARY_PATH", "")
    os.environ["LD_LIBRARY_PATH"] = ":".join(cu_paths + ([existing_ld] if existing_ld else []))

import time
import argparse
import logging

PROJECT_ROOT = Path("/mnt/HDD/Agentic Ai Projects/Vehicle Intelligence System").resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import importlib
from src.pipeline.text_extraction.schemas import (
    PageFilterResult,
    ExtractionResult,
    ChunkingResult,
)

page_filter_mod = importlib.import_module("src.pipeline.text_extraction.01_page_filter")
filter_pdf = page_filter_mod.filter_pdf

docling_gpu_mod = importlib.import_module("src.pipeline.text_extraction.02_docling_gpu")
extract_with_docling_gpu = docling_gpu_mod.extract_with_docling_gpu

pc_chunker_mod = importlib.import_module("src.pipeline.text_extraction.chunker_parent_child")
chunk_parent_child = pc_chunker_mod.chunk_parent_child

pc_ingest_mod = importlib.import_module("src.pipeline.text_extraction.06_qdrant_parent_child_ingest")
ingest_parent_child_to_qdrant = pc_ingest_mod.ingest_parent_child_to_qdrant

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def process_parent_child_manual(
    pdf_path: str,
    output_dir: str = "/mnt/HDD/Agentic Ai Projects/Vehicle Intelligence System/data",
    max_pages: int = None,
    clean_temp_files: bool = True,
) -> ChunkingResult:
    """
    Executes Parent-Child Extraction & Ingestion:
    1. Filter noise pages
    2. Docling GPU layout + intact table extraction
    3. Parent-Child Hierarchical Chunking (300-token children + full parent context & cross-page spans)
    4. Dedicated Qdrant Collection ingestion (vehicle_manuals_parent_child)
    """
    src_pdf = Path(pdf_path).resolve()
    if not src_pdf.exists():
        raise FileNotFoundError(f"PDF not found: {src_pdf}")

    out_base = Path(output_dir).resolve()
    md_dir = out_base / "processed_markdowns"
    chunk_dir = out_base / "processed_parent_child_chunks"
    temp_dir = out_base / "temp_filtered"

    md_dir.mkdir(parents=True, exist_ok=True)
    chunk_dir.mkdir(parents=True, exist_ok=True)
    temp_dir.mkdir(parents=True, exist_ok=True)

    pipeline_start = time.time()
    logger.info(f"=== [PARENT-CHILD] PIPELINE START: {src_pdf.name} ===")

    filter_res: PageFilterResult = filter_pdf(str(src_pdf), output_dir=str(temp_dir))
    logger.info(f"Retained {len(filter_res.kept_pages)}/{filter_res.total_original_pages} pages.")

    try:
        extraction_res: ExtractionResult = extract_with_docling_gpu(
            filter_result=filter_res,
            output_dir=str(md_dir),
            max_pages=max_pages,
        )

        stem = src_pdf.stem
        md_file = md_dir / f"{stem}.md"
        if not md_file.exists():
            md_file.write_text(extraction_res.clean_markdown, encoding="utf-8")

        # Parent-Child Chunking
        logger.info("[Parent-Child Stage] Generating parent sections & compact child retrieval vectors...")
        chunking_res: ChunkingResult = chunk_parent_child(extraction_res)

        # Save chunks to disk
        chunks_file = chunk_dir / f"{stem}_parent_child_chunks.json"
        chunks_file.write_text(chunking_res.model_dump_json(indent=2), encoding="utf-8")
        logger.info(f"Saved {chunking_res.total_chunks} parent-child chunks to: {chunks_file}")

        # Direct ingestion into Qdrant ('vehicle_manuals_parent_child')
        logger.info("[Qdrant Stage] Ingesting into 'vehicle_manuals_parent_child'...")
        ingest_stats = ingest_parent_child_to_qdrant(chunking_res)
        logger.info(f"Parent-Child Ingest Stats: Upserted={ingest_stats['inserted']} chunks")

        total_elapsed = round(time.time() - pipeline_start, 2)
        logger.info(f"=== PIPELINE COMPLETE FOR {src_pdf.name} in {total_elapsed}s ===")
        return chunking_res

    finally:
        if clean_temp_files:
            filtered_temp = Path(filter_res.filtered_pdf_path)
            if filtered_temp.exists():
                filtered_temp.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Vehicle Intelligence System - Parent-Child Pipeline")
    parser.add_argument("--pdf", type=str, default=None, help="Process single manual")
    parser.add_argument(
        "--folder",
        type=str,
        default="/mnt/HDD/Agentic Ai Projects/Vehicle Intelligence System/data/raw_manuals/royal_enfield",
        help="Folder containing all motorcycle manuals"
    )
    parser.add_argument("--max-pages", type=int, default=None, help="Max pages limit (None for full manuals)")
    parser.add_argument(
        "--output-dir",
        type=str,
        default="/mnt/HDD/Agentic Ai Projects/Vehicle Intelligence System/data",
        help="Output directory"
    )

    args = parser.parse_args()

    if args.pdf:
        pdf_files = [Path(args.pdf).resolve()]
    else:
        pdf_files = sorted(Path(args.folder).resolve().glob("*.pdf"))

    print("\n" + "=" * 70)
    print(f"PARENT-CHILD BATCH INGESTION: {len(pdf_files)} PDF MANUALS")
    print("=" * 70)

    summary = []
    for idx, pdf in enumerate(pdf_files, 1):
        print(f"\n>>> [{idx}/{len(pdf_files)}] PROCESSING PARENT-CHILD: {pdf.name} <<<")
        try:
            res = process_parent_child_manual(
                pdf_path=str(pdf),
                output_dir=args.output_dir,
                max_pages=args.max_pages,
            )
            summary.append({
                "manual": pdf.name,
                "status": "SUCCESS",
                "chunks": res.total_chunks,
                "tables": res.total_table_chunks,
            })
        except Exception as e:
            logger.error(f"Failed processing {pdf.name}: {e}", exc_info=True)
            summary.append({
                "manual": pdf.name,
                "status": f"FAILED: {e}",
                "chunks": 0,
                "tables": 0,
            })

    print("\n" + "=" * 70)
    print("PARENT-CHILD BATCH INGESTION COMPLETE")
    print("=" * 70)
    for rec in summary:
        print(f"[{rec['status']}] {rec['manual']}: {rec['chunks']} chunks ({rec['tables']} tables)")
