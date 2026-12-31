"""PDF validation and page-by-page text extraction using pypdf."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PdfReadError

MAX_FILE_SIZE_MB = 20
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024


class DocumentLoadError(Exception):
    """Friendly validation or parsing error raised for a rejected file."""


@dataclass
class PageContent:
    """Extracted text for a single 1-indexed PDF page."""

    doc_name: str
    page: int
    text: str


@dataclass
class LoadedDocument:
    """Container for a validated and extracted PDF document."""

    doc_name: str
    num_pages: int
    pages: list[PageContent]

    @property
    def total_chars(self) -> int:
        return sum(len(p.text) for p in self.pages)

    @property
    def non_empty_pages(self) -> int:
        return sum(1 for p in self.pages if p.text.strip())


def validate_and_load_pdf(file_path: str | os.PathLike, display_name: str | None = None) -> LoadedDocument:
    """Validate a PDF file and extract text page by page.

    Rejects:
      - missing files
      - non-PDF extensions or files missing the `%PDF-` header
      - empty files (0 bytes)
      - files larger than 20 MB
      - corrupted or encrypted PDFs
      - PDFs with no extractable text (e.g., scanned images)
    """
    path = Path(file_path)
    doc_name = display_name or path.name

    if not path.exists() or not path.is_file():
        raise DocumentLoadError(f"'{doc_name}': File not found.")

    if path.suffix.lower() != ".pdf":
        raise DocumentLoadError(
            f"'{doc_name}': Rejected because only PDF files (.pdf) are supported."
        )

    file_size = path.stat().st_size
    if file_size == 0:
        raise DocumentLoadError(f"'{doc_name}': Rejected because the file is empty (0 bytes).")

    if file_size > MAX_FILE_SIZE_BYTES:
        size_mb = file_size / (1024 * 1024)
        raise DocumentLoadError(
            f"'{doc_name}': Rejected because it is {size_mb:.1f} MB (maximum allowed is {MAX_FILE_SIZE_MB} MB)."
        )

    try:
        with path.open("rb") as fh:
            header = fh.read(5)
    except OSError as exc:
        raise DocumentLoadError(f"'{doc_name}': Could not read file ({exc}).") from None

    if not header.startswith(b"%PDF-"):
        raise DocumentLoadError(
            f"'{doc_name}': Rejected because its contents are not a valid PDF file."
        )

    try:
        reader = PdfReader(str(path))
    except PdfReadError:
        raise DocumentLoadError(
            f"'{doc_name}': Rejected because the PDF is corrupted or cannot be parsed."
        ) from None
    except Exception as exc:
        raise DocumentLoadError(f"'{doc_name}': Failed to open PDF ({exc}).") from None

    if getattr(reader, "is_encrypted", False):
        try:
            decrypted = reader.decrypt("")
            if not decrypted:
                raise DocumentLoadError(
                    f"'{doc_name}': Rejected because the PDF is password-protected."
                )
        except DocumentLoadError:
            raise
        except Exception:
            raise DocumentLoadError(
                f"'{doc_name}': Rejected because the PDF is password-protected."
            ) from None

    if len(reader.pages) == 0:
        raise DocumentLoadError(f"'{doc_name}': Rejected because the PDF contains zero pages.")

    pages: list[PageContent] = []
    for page_idx, page_obj in enumerate(reader.pages, start=1):
        try:
            raw_text = page_obj.extract_text() or ""
        except Exception:
            raw_text = ""
        # Clean stray null bytes and normalize line endings.
        cleaned = raw_text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n").strip()
        pages.append(PageContent(doc_name=doc_name, page=page_idx, text=cleaned))

    if sum(len(p.text) for p in pages) == 0:
        raise DocumentLoadError(
            f"'{doc_name}': Rejected because no extractable text was found "
            "(it may be a scanned image PDF; OCR is not enabled)."
        )

    return LoadedDocument(doc_name=doc_name, num_pages=len(pages), pages=pages)


def load_directory(dir_path: str | os.PathLike) -> tuple[list[LoadedDocument], list[tuple[str, str]]]:
    """Load all PDF files in a directory, collecting per-file errors without stopping."""
    folder = Path(dir_path)
    loaded: list[LoadedDocument] = []
    errors: list[tuple[str, str]] = []

    if not folder.exists() or not folder.is_dir():
        return loaded, [(str(folder), "Sample documents directory does not exist.")]

    for entry in sorted(folder.iterdir()):
        if not entry.is_file():
            continue
        if entry.suffix.lower() != ".pdf":
            continue
        try:
            loaded.append(validate_and_load_pdf(entry))
        except DocumentLoadError as exc:
            errors.append((entry.name, str(exc)))

    return loaded, errors
