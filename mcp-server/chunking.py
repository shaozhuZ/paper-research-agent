"""PDF -> chunks. Used by index_paper and by the eval scripts.

Keep this the only place that decides how papers are split. The eval set
stores gold answers as (filename, chunk_id); if indexing and eval ever split
differently, those ids point at different text and every score is wrong.
"""
from __future__ import annotations

import io
import os
import re
from bisect import bisect_right

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "800"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "120"))


def extract_text(pdf_bytes: bytes) -> str:
    reader = PdfReader(io.BytesIO(pdf_bytes))
    return "\n\n".join(page.extract_text() or "" for page in reader.pages).strip()


def split_pdf(pdf_bytes: bytes, filename: str, domain: str) -> list[Document]:
    reader = PdfReader(io.BytesIO(pdf_bytes))
    pages = [page.extract_text() or "" for page in reader.pages]
    metadata = reader.metadata or {}
    doi = document_doi(str(metadata.get("/doi") or metadata.get("/DOI") or ""), pages[0] if pages else "")
    return split_pages(pages, filename, domain, doi)


def document_doi(value: str, first_page: str) -> str | None:
    """Prefer document metadata. Accept only an unambiguous labelled header DOI."""
    pattern = r"10\.\d{4,9}/[-._;()/:A-Z0-9]+"
    match = re.fullmatch(r"(?:https?://doi.org/|doi:\s*)?(" + pattern + ")", value.strip(), re.I)
    if match:
        return match[1]
    found = re.findall(r"(?im)^\s*(?:doi:\s*|https?://doi.org/)(" + pattern + r")\s*$", first_page[:1500])
    return found[0].rstrip(".,") if len(found) == 1 else None


def split_pages(pages: list[str], filename: str, domain: str, doi: str | None) -> list[Document]:
    raw = "\n\n".join(pages)
    starts = [0]
    for page in pages[:-1]:
        starts.append(starts[-1] + len(page) + 2)
    offset = len(raw) - len(raw.lstrip())
    text = raw.strip()
    if not text:
        raise ValueError(f"Could not extract text from {filename}.")

    splitter = RecursiveCharacterTextSplitter(
        add_start_index=True,
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""],
    )
    doc = Document(page_content=text, metadata={"filename": filename, "domain": domain})
    chunks = splitter.split_documents([doc])
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = i
        start = chunk.metadata.pop("start_index")
        locator = {"doi": doi}
        if start >= 0 and text.startswith(chunk.page_content, start):
            locator.update(page=bisect_right(starts, offset + start),
                           end_page=bisect_right(starts, offset + start + len(chunk.page_content) - 1))
        chunk.metadata["locator"] = locator
    return chunks
