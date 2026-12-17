import re
import logging
from pathlib import Path
from typing import Optional, List, Dict
import pymupdf

try:
    from src.pipeline.text_extraction.schemas import PageDecision, PageFilterResult
except ModuleNotFoundError:
    from schemas import PageDecision, PageFilterResult

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Pre-compiled single combined regex with named capture groups: O(1) single-pass regex engine match
COMPILED_EXCLUDE_REGEX = re.compile(
    r"(?P<personal_information>PERSONAL\s+AND\s+MOTORCYCLE\s+INFORMATION|OWNER'?S?\s+PERSONAL\s+INFORMATION|CUSTOMER\s+INFORMATION)"
    r"|(?P<service_record>SERVICE\s*/?\s*MAINTENANCE\s+RECORD|RECORD\s+OF\s+SERVICES?|SERVICE\s+HISTORY\s+RECORD|PERIODIC\s+MAINTENANCE\s+RECORD|LOG\s+CARD)",
    re.IGNORECASE
)


def get_page_text(page: pymupdf.Page) -> str:
    """Extracts raw text sorted by reading order."""
    return page.get_text("text", sort=True).strip()


def classify_page(page: pymupdf.Page, page_number: int, total_pages: int) -> tuple[str, Optional[str]]:
    """
    Classifies a page using top-30% bounding-box inspection.
    Returns (classification_category, reason).
    """
    # 0. Always skip the very first 2 pages (covers / title pages)
    if page_number <= 2:
        return "exclude_front_matter", f"Skipped front page {page_number} (first 2 pages)."

    text = get_page_text(page)
    lines = [x.strip() for x in text.splitlines() if x.strip()]

    # Skip front-matter boilerplate pages
    upper_text = re.sub(r"\s+", " ", text).upper()
    for kw in ("PERSONAL & MOTORCYCLE INFORMATION", "CONTENTS", "FOREWORD"):
        if kw in upper_text:
            return "exclude_front_matter", f"Page contains '{kw}'."

    # Blank or image-only page check
    if not lines:
        return "review_blank_or_image_only", "No selectable text found on page."

    width = page.rect.width
    height = page.rect.height
    # Inspect text in the top 30% of the page using official pymupdf.Rect (no fitz)
    clip_rect = pymupdf.Rect(0, 0, width, height * 0.30)
    top_text = page.get_text("text", clip=clip_rect).strip()
    normalized_top = re.sub(r"\s+", " ", top_text).upper()

    # 1. Match pre-compiled exclusion regex in a single O(1) pass (0 loops)
    match = COMPILED_EXCLUDE_REGEX.search(normalized_top)
    if match:
        category = match.lastgroup
        return f"exclude_{category}", f"Matched exclusion pattern '{match.group()}' in top header."

    # 2. Exclude standalone 'NOTES' page (even with page numbers)
    non_num_lines = [l for l in lines if not l.isdigit()]
    if len(non_num_lines) <= 2 and re.fullmatch(r"NOTES?[\s:.-]*", " ".join(non_num_lines), re.I):
        return "exclude_notes", "Page contains only a generic 'NOTES' heading."

    # 3. Last pages: exclude sparse trailing pages (back covers, part numbers, blank/image pages)
    if page_number > total_pages - 5 and len(text.strip()) < 100:
        return "exclude_trailing_sparse", "Sparse trailing page (< 100 chars); excluded."

    return "keep", None


def filter_pdf(
    pdf_path: str,
    output_dir: Optional[str] = None
) -> PageFilterResult:
    """
    Scans any PDF dynamically, classifies every page, and outputs a clean,
    filtered temporary PDF ready for Docling extraction.
    """
    src_file = Path(pdf_path).resolve()
    if not src_file.exists():
        raise FileNotFoundError(f"Source PDF does not exist: {src_file}")

    target_dir = Path(output_dir).resolve() if output_dir else src_file.parent
    target_dir.mkdir(parents=True, exist_ok=True)
    filtered_pdf_path = target_dir / f"{src_file.stem}_filtered_temp.pdf"

    logger.info(f"Scanning PDF for page classification: {src_file.name}")

    page_decisions: List[PageDecision] = []
    kept_pages: List[int] = []
    excluded_pages: List[int] = []
    review_pages: List[int] = []

    with pymupdf.open(str(src_file)) as source:
        total_pages = len(source)

        for index, page in enumerate(source):
            page_no = index + 1
            category, reason = classify_page(page, page_no, total_pages)

            decision = PageDecision(
                original_pdf_page=page_no,
                classification=category,
                reason=reason
            )
            page_decisions.append(decision)

            if category.startswith("exclude_"):
                excluded_pages.append(page_no)
            else:
                kept_pages.append(page_no)
                if category.startswith("review_"):
                    review_pages.append(page_no)

        if not kept_pages:
            raise RuntimeError(f"All {total_pages} pages were excluded from {src_file.name}.")

        # Generate the filtered PDF containing only retained pages
        with pymupdf.open() as filtered:
            for page_no in kept_pages:
                filtered.insert_pdf(source, from_page=page_no - 1, to_page=page_no - 1)
            filtered.save(str(filtered_pdf_path))

    # 1-indexed filtered page index -> original PDF page index
    page_mapping = {
        new_idx: orig_idx
        for new_idx, orig_idx in enumerate(kept_pages, start=1)
    }

    logger.info(
        f"Scan complete: {total_pages} total | {len(kept_pages)} retained | "
        f"{len(excluded_pages)} excluded: {excluded_pages} | {len(review_pages)} review"
    )

    return PageFilterResult(
        original_pdf_path=str(src_file),
        filtered_pdf_path=str(filtered_pdf_path),
        total_original_pages=total_pages,
        kept_pages=kept_pages,
        excluded_pages=excluded_pages,
        review_pages=review_pages,
        page_decisions=page_decisions,
        page_mapping=page_mapping
    )


if __name__ == "__main__":
    import sys
    test_pdf = sys.argv[1] if len(sys.argv) > 1 else "/mnt/HDD/Agentic Ai Projects/Vehicle Intelligence System/data/raw_manuals/royal_enfield/hunter_350_bs6.pdf"
    result = filter_pdf(test_pdf, "/tmp")
    print(f"\n--- FILTER RESULT ---")
    print(f"Original Pages: {result.total_original_pages}")
    print(f"Excluded Pages: {result.excluded_pages}")
    print(f"Retained Pages: {len(result.kept_pages)}")
    print(f"Filtered PDF saved to: {result.filtered_pdf_path}")
