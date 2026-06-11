from __future__ import annotations

from pathlib import Path

from PyPDF2 import PdfReader

from .models import Document


SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf"}


def load_text_document(path: Path) -> list[Document]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    return [Document(text=text, source=str(path), page=None)]


def load_pdf_document(path: Path) -> list[Document]:
    reader = PdfReader(str(path))
    pages: list[Document] = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        cleaned = " ".join(text.split())
        if cleaned:
            pages.append(Document(text=cleaned, source=str(path), page=page_number))

    return pages


def load_documents(data_dir: str | Path) -> list[Document]:
    """Load .txt, .md, and .pdf files recursively from a folder."""
    data_path = Path(data_dir)
    if not data_path.exists():
        raise FileNotFoundError(f"Document folder does not exist: {data_path}")

    documents: list[Document] = []
    files = sorted(
        path for path in data_path.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    if not files:
        raise FileNotFoundError(
            f"No supported documents found in {data_path}. Add .txt, .md, or .pdf files."
        )

    for path in files:
        suffix = path.suffix.lower()
        if suffix in {".txt", ".md"}:
            documents.extend(load_text_document(path))
        elif suffix == ".pdf":
            documents.extend(load_pdf_document(path))

    return documents
