from __future__ import annotations

import hashlib
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from src.config.settings import Guideline, load_manifest
from src.models import Chunk

RECOMMENDATION_RE = re.compile(r"\b(\d+\.\d+(?:\.\d+){0,2})\b")
PAGE_NUMBER_RE = re.compile(r"^(?:page\s+)?\d+(?:\s+of\s+\d+)?$", re.I)


@dataclass
class ExtractedPage:
    page_number: int
    text: str
    section: str | None = None
    subsection: str | None = None
    recommendation_ids: list[str] | None = None


def _extract_with_pypdf(pdf_path: Path) -> list[str]:
    try:
        from pypdf import PdfReader
    except ImportError:
        return []
    reader = PdfReader(str(pdf_path))
    return [(page.extract_text() or "") for page in reader.pages]


def _extract_with_pdftotext(pdf_path: Path) -> list[str]:
    completed = subprocess.run(["pdftotext", "-layout", str(pdf_path), "-"], check=True, capture_output=True, text=True)
    return completed.stdout.split("\f")


def extract_pages(pdf_path: Path) -> list[ExtractedPage]:
    texts = _extract_with_pypdf(pdf_path)
    if not texts or sum(bool(text.strip()) for text in texts) < max(1, len(texts) // 2):
        texts = _extract_with_pdftotext(pdf_path)
    while texts and not texts[-1].strip():
        texts.pop()
    return [ExtractedPage(index + 1, text) for index, text in enumerate(texts)]


def _normalise_line(line: str) -> str:
    return re.sub(r"\s+", " ", line.strip()).lower()


def clean_pages(pages: list[ExtractedPage]) -> list[ExtractedPage]:
    line_counts: dict[str, int] = {}
    for page in pages:
        seen: set[str] = set()
        for raw in page.text.splitlines():
            norm = _normalise_line(raw)
            if norm and norm not in seen:
                line_counts[norm] = line_counts.get(norm, 0) + 1
                seen.add(norm)
    repeated = {line for line, count in line_counts.items() if count >= max(2, len(pages) // 20)}
    cleaned: list[ExtractedPage] = []
    for page in pages:
        lines: list[str] = []
        for raw in page.text.splitlines():
            norm = _normalise_line(raw)
            if not norm or norm in repeated or PAGE_NUMBER_RE.match(norm):
                continue
            line = re.sub(r"[ \t]+", " ", raw).strip()
            line = re.sub(r"\s+([,.;:])", r"\1", line)
            if line:
                lines.append(line)
        page.text = "\n".join(lines).strip()
        cleaned.append(page)
    return cleaned


def _is_heading(line: str) -> bool:
    if not line or len(line) > 140 or line.endswith((".", ";", ":")):
        return False
    if re.match(r"^(recommendations|quality statement|information for the public|context|terms used|implementation|update information|about this guideline)\b", line, re.I):
        return True
    if re.match(r"^\d+(?:\.\d+)*\s+\S+", line) and len(line.split()) <= 18:
        return True
    words = line.split()
    return len(words) <= 12 and line == line.title() and not re.search(r"\d{2,}", line)


def annotate_structure(pages: list[ExtractedPage]) -> list[ExtractedPage]:
    current_section: str | None = None
    current_subsection: str | None = None
    for page in pages:
        page_ids: list[str] = []
        for line in page.text.splitlines():
            if _is_heading(line):
                if re.match(r"^\d+\s+", line) or line.lower() in {"recommendations", "context", "terms used", "implementation"}:
                    current_section, current_subsection = line, None
                elif current_section:
                    current_subsection = line
                else:
                    current_section = line
            page_ids.extend(RECOMMENDATION_RE.findall(line))
        page.section = current_section
        page.subsection = current_subsection
        page.recommendation_ids = sorted(set(page_ids), key=page_ids.index)
    return pages


def _words(text: str) -> list[str]:
    return re.findall(r"\S+", text)


def _stable_chunk_id(guideline_id: str, page_start: int, page_end: int, ordinal: int, content: str) -> str:
    digest = hashlib.sha1(f"{guideline_id}|{page_start}|{page_end}|{ordinal}|{content}".encode()).hexdigest()[:12]
    return f"{guideline_id.lower()}-chunk-{digest}"


def chunk_pages(pages: list[ExtractedPage], guideline: Guideline, source_sha256: str, target_tokens: int = 620, overlap_tokens: int = 70) -> list[Chunk]:
    chunks: list[Chunk] = []
    buffer: list[str] = []
    buffer_pages: list[int] = []
    buffer_ids: list[str] = []
    buffer_section: str | None = None
    buffer_subsection: str | None = None
    ordinal = 0

    def flush() -> None:
        nonlocal buffer, buffer_pages, buffer_ids, buffer_section, buffer_subsection, ordinal
        content = " ".join(part.strip() for part in buffer if part.strip()).strip()
        if not content:
            return
        ordinal += 1
        page_start, page_end = min(buffer_pages), max(buffer_pages)
        ids = list(dict.fromkeys(buffer_ids))
        chunk = Chunk(
            chunk_id=_stable_chunk_id(guideline.guideline_id, page_start, page_end, ordinal, content),
            document_id=guideline.document_id,
            guideline_id=guideline.guideline_id,
            organization=guideline.organization,
            disease=guideline.disease,
            clinical_scope=guideline.clinical_scope,
            document_title=guideline.title,
            section=buffer_section,
            subsection=buffer_subsection,
            recommendation_id=ids[0] if len(ids) == 1 else (";".join(ids) if ids else None),
            page_start=page_start,
            page_end=page_end,
            publication_date=guideline.publication_date,
            last_updated=guideline.last_updated,
            source_url=guideline.source_url,
            content=content,
            token_count=len(_words(content)),
            source_sha256=source_sha256,
        )
        chunks.append(chunk)
        carry = _words(content)[-overlap_tokens:]
        buffer = [" ".join(carry)] if carry else []
        buffer_pages = [page_end] if carry else []
        buffer_ids = ids[-1:] if carry else []

    for page in pages:
        for paragraph in re.split(r"\n\s*\n|(?<=\.)\s+(?=\d+\.\d+\s)", page.text):
            paragraph = re.sub(r"\s+", " ", paragraph).strip()
            if not paragraph:
                continue
            paragraph_words = _words(paragraph)
            if buffer_section is not None and page.section != buffer_section and buffer:
                flush()
            buffer_section = page.section
            buffer_subsection = page.subsection
            if len(_words(" ".join(buffer + [paragraph]))) > 800 and buffer:
                flush()
            if len(paragraph_words) > 800:
                for start in range(0, len(paragraph_words), target_tokens - overlap_tokens):
                    part = " ".join(paragraph_words[start:start + target_tokens])
                    buffer.extend([part])
                    buffer_pages.append(page.page_number)
                    buffer_ids.extend(page.recommendation_ids or [])
                    flush()
            else:
                buffer.append(paragraph)
                buffer_pages.append(page.page_number)
                buffer_ids.extend(page.recommendation_ids or [])
            if len(_words(" ".join(buffer))) >= target_tokens:
                flush()
    flush()
    return chunks


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def ingest_guideline(guideline: Guideline, raw_dir: Path) -> list[Chunk]:
    pdf_path = raw_dir / guideline.filename
    if not pdf_path.exists():
        raise FileNotFoundError(pdf_path)
    pages = annotate_structure(clean_pages(extract_pages(pdf_path)))
    return chunk_pages(pages, guideline, sha256_file(pdf_path))


def ingest_all(manifest_path: Path | None = None, raw_dir: Path | None = None) -> list[Chunk]:
    manifest = load_manifest(manifest_path) if manifest_path else load_manifest()
    source_dir = raw_dir or Path(__file__).resolve().parents[2] / "data" / "raw_pdfs"
    chunks: list[Chunk] = []
    for guideline in manifest:
        chunks.extend(ingest_guideline(guideline, source_dir))
    return chunks
