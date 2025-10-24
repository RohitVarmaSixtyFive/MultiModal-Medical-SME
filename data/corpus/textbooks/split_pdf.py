# read in a pdf using fitz and split it into n parts and save each part as a separate pdf
import os
import json
import fitz  # PyMuPDF
from typing import List


def split_pdf(input_pdf_path: str, output_dir: str, n_parts: int) -> List[str]:
    """
    Splits a PDF into n parts and saves each part as a separate PDF.

    Args:
        input_pdf_path (str): Path to the input PDF file.
        output_dir (str): Directory where the split PDFs will be saved.
        n_parts (int): Number of parts to split the PDF into.

    Returns:
        List[str]: List of file paths to the split PDF files.
    """
    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)

    # Open the input PDF
    pdf_document = fitz.open(input_pdf_path)
    total_pages = pdf_document.page_count
    pages_per_part = total_pages // n_parts
    split_pdf_paths = []

    for part in range(n_parts):
        start_page = part * pages_per_part
        # Ensure the last part includes any remaining pages
        end_page = (part + 1) * pages_per_part if part < n_parts - 1 else total_pages

        # Create a new PDF for this part
        new_pdf = fitz.open()
        for page_num in range(start_page, end_page):
            new_pdf.insert_pdf(pdf_document, from_page=page_num, to_page=page_num)

        # Save the new PDF
        split_pdf_path = os.path.join(output_dir, f"part_{part + 1}.pdf")
        new_pdf.save(split_pdf_path)
        new_pdf.close()
        split_pdf_paths.append(split_pdf_path)

    pdf_document.close()
    return split_pdf_paths

split_pdf("clinical_infectious_disease.pdf", "clinical_infectious_disease", 5)
split_pdf("harrisons_infectious_diseases.pdf", "harrisons_infectious_diseases", 4)