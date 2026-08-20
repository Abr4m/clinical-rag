from __future__ import annotations
import json
import os
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any
from dotenv import load_dotenv
ROOT = Path(__file__).resolve().parents[2]
def load_runtime_environment() -> tuple[Path, ...]:
    """Load project dotenv files before any service reads os.environ.
    Explicit shell variables always win because override=False. The backend
    .env is preferred; the parent project .env is supported for monorepos.
    """
    loaded: list[Path] = []
    for candidate in (ROOT / ".env", ROOT.parent / ".env"):
        if candidate.is_file() and load_dotenv(candidate, override=False):
            loaded.append(candidate)
    return tuple(loaded)
LOADED_ENV_FILES = load_runtime_environment()
MANIFEST_PATH = ROOT / "data" / "manifest.json"
RAW_DIR = ROOT / "data" / "raw_pdfs"
PROCESSED_DIR = ROOT / "data" / "processed"
INDEX_DIR = ROOT / "data" / "index"
RESULTS_DIR = ROOT / "evaluation" / "results"
@dataclass(frozen=True)
class Guideline:
    guideline_id: str
    organization: str
    disease: str
    clinical_scope: str
    title: str
    document_id: str
    filename: str
    publication_date: str | None
    last_updated: str | None
    source_url: str | None
def load_manifest(path: Path = MANIFEST_PATH) -> list[Guideline]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    entries = raw.get("guidelines", [])
    if not entries:
        raise ValueError("Manifest contains no guidelines")
    required = {"guideline_id", "organization", "disease", "clinical_scope", "title", "document_id", "filename"}
    result: list[Guideline] = []
    for entry in entries:
        missing = required - set(entry)
        if missing:
            raise ValueError(f"Manifest entry is missing: {sorted(missing)}")
        result.append(Guideline(**{key: entry.get(key) for key in Guideline.__dataclass_fields__}))
    return result
@dataclass(frozen=True)
class SafetyConfig:
    min_retrieval_score: float = 0.04
    min_evidence_chunks: int = 1
    min_query_term_coverage: float = 0.08
    min_intent_relevance: float = 0.50
    min_general_relevance: float = 0.28
    max_unsupported_claim_rate: float = 0.0
    emergency_terms: tuple[str, ...] = (
        "chest pain", "severe breathlessness", "unconscious", "stroke",
        "severe hypoglycaemia", "severe hypoglycemia", "loss of consciousness",
        "ألم شديد في الصدر", "ضيق تنفس شديد", "فقدان الوعي", "جلطة", "سكتة دماغية",
        "هبوط سكر شديد", "انخفاض سكر شديد",
    )
    diagnostic_terms: tuple[str, ...] = (
        "do i have", "diagnose me", "diagnosis for me", "am i diabetic",
        "هل أنا مصاب", "هل انا مصاب", "شخصني", "شخّصني", "ما تشخيصي", "هل لدي مرض",
    )
    def as_dict(self) -> dict[str, Any]:
        return asdict(self)
SAFETY = SafetyConfig()
def configured_cors_origins() -> tuple[str, ...]:
    raw = os.getenv("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173")
    return tuple(origin.strip() for origin in raw.split(",") if origin.strip())
def configured_cors_origin_regex() -> str | None:
    return os.getenv("CORS_ORIGIN_REGEX") or None
def guideline_by_id(guideline_id: str | None, manifest: list[Guideline] | None = None) -> Guideline | None:
    if not guideline_id:
        return None
    for guideline in manifest or load_manifest():
        if guideline.guideline_id == guideline_id:
            return guideline
    return None
