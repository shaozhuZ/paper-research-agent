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


_HEADING = re.compile(
    r"(?:\d+(?:\.\d+)*\.?\s+[A-Z][^.!?]{1,75}|abstract|introduction|background|"
    r"related work|methods?|results|discussion|conclusions?|references|appendix)",
    re.I,
)
_CAPTION = re.compile(r"table\s+(?:\d+|[ivx]+)\b", re.I)


def layout_blocks(text: str, section: str = ""):
    """Group text-layer lines without normalizing column spacing inside tables."""
    lines = []
    kind = "text"
    for raw in [*text.splitlines(), ""]:
        line = raw.strip()
        heading = _HEADING.fullmatch(line) if not re.search(r"\s{3,}", line) else None
        if not line or heading:
            if lines:
                yield section, kind, "\n".join(lines)
            lines = []
            kind = "text"
            if heading:
                section = line
                yield section, "heading", line
            continue
        if _CAPTION.match(line) or re.search(r"\S\s{3,}\S", line):
            next_kind = "table"
        elif len(line) < 150 and re.search(r"[=≈∑∫≤≥]", line):
            next_kind = "equation"
        else:
            next_kind = "text"
        if lines and kind != next_kind:
            yield section, kind, "\n".join(lines)
            lines = []
        kind = next_kind
        lines.append(raw.rstrip())
        if kind == "equation":
            yield section, kind, lines.pop()


def split_layout_pdf(pdf_bytes: bytes, filename: str, domain: str) -> list[Document]:
    """Experimental layout corpus only. Its IDs are incompatible with the default index."""
    reader = PdfReader(io.BytesIO(pdf_bytes))
    metadata = reader.metadata or {}
    doi = document_doi(str(metadata.get("/doi") or metadata.get("/DOI") or ""),
                       reader.pages[0].extract_text() or "" if reader.pages else "")
    chunks = []
    section = ""
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP,
                                             separators=["\n", " ", ""])
    for number, page in enumerate(reader.pages, 1):
        text = page.extract_text(extraction_mode="layout") or page.extract_text() or ""
        for section, kind, block in layout_blocks(text, section):
            if kind == "heading":
                continue
            for part in splitter.split_text(block):
                locator = dict(page=number, end_page=number, section=section, kind=kind, doi=doi)
                chunks.append(Document(page_content=part, metadata=dict(
                    filename=filename, domain=domain, chunk_id=len(chunks), locator=locator)))
    if not chunks:
        raise ValueError(f"No layout blocks extracted from {filename}")
    return chunks
