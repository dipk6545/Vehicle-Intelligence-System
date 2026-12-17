import re
import fitz  # PyMuPDF
import pymupdf4llm
import pdfplumber
import camelot
from pathlib import Path

def extract_tables_pdfplumber(pdf_path: str, page_numbers: list[int]) -> dict[int, list[str]]:
    """Extracts tables per page using pdfplumber with bounding boxes."""
    page_tables = {}
    with pdfplumber.open(pdf_path) as pdf:
        for p_no in page_numbers:
            # pdfplumber is 0-indexed
            if p_no - 1 < len(pdf.pages):
                page = pdf.pages[p_no - 1]
                tables = page.extract_tables()
                md_tables = []
                for t in tables:
                    clean_rows = [[cell.replace("\n", " ").strip() if cell else "" for cell in row] for row in t if any(row)]
                    if len(clean_rows) >= 2:
                        headers = clean_rows[0]
                        # check if headers has valid content
                        if any(headers):
                            lines = ["| " + " | ".join(headers) + " |"]
                            lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
                            for row in clean_rows[1:]:
                                while len(row) < len(headers):
                                    row.append("")
                                lines.append("| " + " | ".join(row[:len(headers)]) + " |")
                            md_tables.append("\n".join(lines))
                if md_tables:
                    page_tables[p_no] = md_tables
    return page_tables

def clean_markdown_page(md_text: str) -> str:
    """Removes image tags, image markdown links, and personal info."""
    cleaned = re.sub(r"<!--\s*image\s*-->", "", md_text, flags=re.IGNORECASE)
    cleaned = re.sub(r"<!--\s*Start of picture text\s*-->.*?<!--\s*End of picture text\s*-->", "", cleaned, flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r"!\[.*?\]\(.*?\)", "", cleaned)
    cleaned = re.sub(r"##\s*PERSONAL AND MOTORCYCLE INFORMATION.*?(?=##|\Z)", "", cleaned, flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()

def process_manual(
    pdf_path: str,
    output_md_path: str,
    pages_to_extract: list[int] = None
):
    pdf_file = Path(pdf_path).resolve()
    if not pdf_file.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_file}")

    # Default to 20 content pages (skipping page 7 personal info)
    # 1-indexed pages: 6, and 8 to 27
    if pages_to_extract is None:
        pages_to_extract = [6] + list(range(8, 28))

    # 1. Extract markdown via PyMuPDF4LLM per page (0-indexed)
    print(f"Extracting narrative text & structure with PyMuPDF4LLM...")
    p_indices = [p - 1 for p in pages_to_extract]
    
    # 2. Extract tables via pdfplumber
    print(f"Extracting structured tables with pdfplumber...")
    tables_by_page = extract_tables_pdfplumber(str(pdf_file), pages_to_extract)

    doc = fitz.open(str(pdf_file))
    final_sections = []

    for p_no in pages_to_extract:
        p_idx = p_no - 1
        # Extract markdown for single page
        page_md = pymupdf4llm.to_markdown(doc, pages=[p_idx], write_images=False)
        cleaned_md = clean_markdown_page(page_md)

        # Append high-fidelity tables extracted by pdfplumber for this page if any
        if p_no in tables_by_page:
            for tbl_md in tables_by_page[p_no]:
                # If table is not already in the page markdown, append it cleanly
                first_row = tbl_md.splitlines()[0]
                if first_row not in cleaned_md:
                    cleaned_md += f"\n\n{tbl_md}\n"

        if cleaned_md:
            final_sections.append(cleaned_md)

    combined_markdown = "\n\n---\n\n".join(final_sections)

    out_file = Path(output_md_path).resolve()
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(combined_markdown, encoding="utf-8")

    print(f"Extraction Completed!")
    print(f"Pages processed: {len(pages_to_extract)}")
    print(f"Tables merged: {sum(len(v) for v in tables_by_page.values())}")
    print(f"Saved to: {out_file}")

if __name__ == "__main__":
    pdf = "/mnt/HDD/Agentic Ai Projects/Vehicle Intelligence System/data/raw_manuals/royal_enfield/hunter_350_bs6.pdf"
    out = "/mnt/HDD/Agentic Ai Projects/Vehicle Intelligence System/data/processed_markdowns/hunter_350_pymupdf.md"
    process_manual(pdf, out)
