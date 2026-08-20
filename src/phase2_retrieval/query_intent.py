from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable


_STOPWORDS = {
    "a", "an", "and", "about", "adult", "adults", "are", "be", "can", "does", "for", "give",
    "how", "i", "in", "is", "me", "my", "nice", "of", "recommend", "recommendation", "should",
    "the", "to", "what", "with", "و", "ما", "هل", "عن", "من", "في", "كيف", "هو", "هي",
}
_GENERIC_DISEASE_TERMS = {"type", "2", "diabet", "diabetes", "diabetic", "adult", "adults", "السكري", "السكر"}
_GENERIC_INTENT_TERMS = {
    "symptom", "symptoms", "sign", "signs", "presentation", "diagnos", "diagnostic", "diagnose",
    "test", "tests", "testing", "screening", "confirm", "assessment", "treat", "treatment", "manage",
    "management", "medicine", "medication", "drug", "therapy", "control", "monitor", "monitoring", "measure",
    "measurement", "target", "follow", "review", "complication", "complications",
}


@dataclass(frozen=True)
class QueryIntent:
    name: str
    confidence: float
    anchors: tuple[str, ...]
    expansion_terms: tuple[str, ...] = field(default_factory=tuple)


_INTENT_PROFILES: dict[str, dict[str, tuple[str, ...]]] = {
    "symptoms": {
        "anchors": (
            "symptom", "symptoms", "sign", "signs", "presentation", "thirst", "urinate", "urination",
            "polyuria", "polydipsia", "fatigue", "tired", "weight loss", "blurred vision", "اعراض",
            "أعراض", "علامات", "عطش", "تبول", "إرهاق", "تعب", "فقدان الوزن",
        ),
        "expansion": (
            "symptoms", "signs", "presentation", "hyperglycaemia", "hyperglycemia", "thirst", "urination", "polyuria", "polydipsia", "fatigue", "tired", "weight loss", "blurred vision", "high blood glucose",
        ),
    },
    "diagnosis": {
        "anchors": (
            "diagnose", "diagnosed", "diagnosis", "diagnostic", "test", "tests", "testing", "screening", "confirm", "assessment", "تشخيص",
            "فحص", "تحاليل", "تحليل", "تأكيد",
        ),
        "expansion": (
            "diagnosis", "diagnostic", "test", "testing", "screening", "confirm", "HbA1c", "blood glucose", "fasting glucose", "oral glucose tolerance",
        ),
    },
    "treatment": {
        "anchors": (
            "treat", "treatment", "manage", "management", "medicine", "medication", "drug", "therapy",
            "metformin", "insulin", "glp 1", "sglt 2", "dpp 4", "sulfonylurea", "control", "علاج", "دواء", "أدوية", "السيطرة", "التحكم",
        ),
        "expansion": (
            "treatment", "management", "medicine", "medication", "metformin", "insulin", "GLP 1", "SGLT 2", "DPP 4", "sulfonylurea", "therapy",
        ),
    },
    "monitoring": {
        "anchors": (
            "monitor", "monitoring", "measure", "measurement", "target", "hba1c", "follow up", "review", "self monitoring",
            "مراقبة", "قياس", "الهدف", "المتابعة", "مراجعة",
        ),
        "expansion": (
            "monitoring", "measure", "measurement", "target", "HbA1c", "blood glucose", "self monitoring", "review", "follow up",
        ),
    },
    "complications": {
        "anchors": (
            "complication", "complications", "neuropathy", "retinopathy", "diabetic retinopathy", "gastroparesis", "foot", "eye disease", "اعتلال",
            "مضاعفات", "القدم", "العين",
        ),
        "expansion": (
            "complications", "neuropathy", "retinopathy", "gastroparesis", "diabetic foot", "eye disease", "cardiovascular", "kidney",
        ),
    },
}


# Context labels that commonly contain incidental keyword mentions rather than
# direct answers. These are applied to metadata headings, not the whole chunk body.
_LOW_DIRECTNESS_CONTEXT = (
    "recommendations for research", "why the committee", "update information", "finding more information",
    "contents", "committee details",
)


def normalize(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[إأآا]", "ا", text)
    text = text.replace("ى", "ي").replace("ة", "ه")
    text = re.sub(r"[\u064B-\u065F\u0670]", "", text)
    text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
    return re.sub(r"\s+", " ", text)


def stem(token: str) -> str:
    for suffix in ("ing", "ied", "ed", "es", "s"):
        if token.endswith(suffix) and len(token) > len(suffix) + 3:
            return token[: -len(suffix)]
    return token


def tokens(text: str) -> set[str]:
    return {
        stem(token)
        for token in re.findall(r"[\w]+", normalize(text), flags=re.UNICODE)
        if token not in _STOPWORDS and len(token) > 2
    }


def _anchor_present(text: str, anchor: str) -> bool:
    normalized_text = normalize(text)
    normalized_anchor = normalize(anchor)
    if " " in normalized_anchor:
        return normalized_anchor in normalized_text
    return stem(normalized_anchor) in tokens(normalized_text)


def detect_query_intent(query: str) -> QueryIntent:
    text = normalize(query)
    candidates: list[tuple[int, int, str]] = []
    priority = {"symptoms": 5, "diagnosis": 4, "treatment": 3, "monitoring": 2, "complications": 1}
    for name, profile in _INTENT_PROFILES.items():
        matched = sum(1 for anchor in profile["anchors"] if _anchor_present(text, anchor))
        if name == "diagnosis" and re.search(r"\bdiagnos\w*\b", text):
            matched = max(matched, 1)
        if matched:
            candidates.append((matched, priority[name], name))
    if not candidates:
        return QueryIntent("general", 0.50, (), ())
    matched, _, name = max(candidates)
    profile = _INTENT_PROFILES[name]
    confidence = min(0.98, 0.72 + 0.08 * matched)
    return QueryIntent(name, confidence, profile["anchors"], profile["expansion"])


def expand_query(query: str, intent: QueryIntent | None = None) -> list[str]:
    active_intent = intent or detect_query_intent(query)
    normalized_query = normalize(query)
    variants = [query]
    if active_intent.expansion_terms:
        variants.append(f"{query} {' '.join(active_intent.expansion_terms)}")
    topic_aliases = {
        "clinic blood pressure": "blood pressure measurement clinic measurement ABPM HBPM",
        "target blood pressure": "blood pressure targets clinic blood pressure ABPM HBPM",
        "weight management": "weight loss obesity weight management diabetes",
        "retinopathy": "diabetic retinopathy eye disease retinal screening",
        "diagnosis": "diagnostic assessment diagnosis testing",
        "diagnosed": "diagnostic assessment diagnosis testing",
        "metformin": "metformin initial medicines treatment",
    }
    for topic, aliases in topic_aliases.items():
        if topic in normalized_query:
            variants.append(f"{query} {aliases}")
    return list(dict.fromkeys(variants))


def intent_matches(text: str, intent: QueryIntent) -> list[str]:
    anchors = intent.anchors
    if intent.name == "diagnosis":
        # “diagnosed” in a chunk often refers to a comorbidity, not diabetes
        # diagnosis. Keep it for query detection but not evidence matching.
        anchors = tuple(anchor for anchor in anchors if anchor != "diagnosed")
    return [anchor for anchor in anchors if _anchor_present(text, anchor)]


def _specific_query_terms(query: str) -> set[str]:
    return tokens(query) - {stem(term) for term in _GENERIC_DISEASE_TERMS} - _GENERIC_INTENT_TERMS


def _phrase_matches(query: str, content: str) -> list[str]:
    query_tokens = [token for token in normalize(query).split() if token not in _STOPWORDS and len(token) > 2]
    content_normalized = normalize(content)
    phrases: list[str] = []
    for width in (4, 3, 2):
        for start in range(max(0, len(query_tokens) - width + 1)):
            phrase = " ".join(query_tokens[start : start + width])
            if phrase and phrase in content_normalized and phrase not in phrases:
                phrases.append(phrase)
    return phrases


def _expansion_matches(content: str, intent: QueryIntent) -> list[str]:
    return [term for term in intent.expansion_terms if _anchor_present(content, term)]


def relevance_for_chunk(
    query: str,
    content: str,
    intent: QueryIntent,
    section: str | None = None,
    subsection: str | None = None,
) -> tuple[float, list[str], str]:
    """Return a calibrated 0..1 answerability score, not a raw rank score.

    The score rewards direct intent evidence and intent expansion matches. It
    penalizes low-directness headings such as research recommendations, while
    avoiding broad penalties based on unrelated text elsewhere in a long chunk.
    """
    normalized_query = normalize(query)
    normalized_content = normalize(content)
    heading = normalize(" ".join(part or "" for part in (section, subsection)))
    content_tokens = tokens(normalized_content)
    heading_tokens = tokens(heading)
    specific_terms = _specific_query_terms(query)
    matched_terms = sorted(term for term in specific_terms if term in content_tokens)
    heading_terms = sorted(term for term in specific_terms if term in heading_tokens)
    matched_intent = intent_matches(normalized_content, intent) if intent.name != "general" else []
    heading_intent = intent_matches(heading, intent) if intent.name != "general" else []
    matched_expansion = _expansion_matches(normalized_content, intent)
    heading_expansion = _expansion_matches(heading, intent)
    phrases = _phrase_matches(query, normalized_content)
    heading_phrases = _phrase_matches(query, heading)
    term_coverage = len(set(matched_terms)) / max(1, len(specific_terms))
    heading_coverage = len(set(heading_terms)) / max(1, len(specific_terms))
    expansion_signal = min(1.0, len(set(matched_expansion)) / 3.0)
    heading_expansion_signal = min(1.0, len(set(heading_expansion)) / 2.0)
    phrase_signal = min(1.0, len(phrases) / 2.0)
    heading_phrase_signal = min(1.0, len(heading_phrases) / 1.0)
    exact_phrase_signal = min(1.0, len([phrase for phrase in phrases if len(phrase.split()) >= 2]) / 2.0)
    exact_heading_phrase_signal = min(1.0, len([phrase for phrase in heading_phrases if len(phrase.split()) >= 2]))
    query_phrases = _phrase_matches(query, normalize(query))
    topic_phrase_in_heading = any(len(phrase.split()) >= 2 and phrase in heading for phrase in query_phrases)
    exact_topic_phrase_in_body = any(len(phrase.split()) >= 2 and phrase in normalized_content for phrase in query_phrases)
    topic_alias_in_heading = bool(heading_expansion or heading_intent or heading_terms)
    topic_word_only = bool(matched_terms or matched_expansion) and not (topic_phrase_in_heading or exact_topic_phrase_in_body or topic_alias_in_heading)
    topic_aliases = {
        "weight management": ("obesity", "weight loss", "weight management"),
        "target blood pressure": ("blood pressure targets", "target blood pressure", "target"),
        "clinic blood pressure": ("clinic blood pressure", "blood pressure measurement", "abpm", "hbp"),
        "retinopathy": ("diabetic retinopathy", "retinopathy", "eye disease"),
        "diagnosis": ("diagnosis", "diagnostic", "testing", "abpm", "hbpm"),
    }
    active_aliases = next((aliases for topic, aliases in topic_aliases.items() if topic in normalized_query), ())
    matched_topic_aliases = [alias for alias in active_aliases if alias in normalized_content]
    heading_topic_aliases = [alias for alias in active_aliases if alias in heading]
    topic_alias_signal = min(1.0, len(matched_topic_aliases) / 2.0)
    heading_topic_alias_signal = min(1.0, len(heading_topic_aliases) / 1.0)
    intent_signal = 1.0 if heading_intent else 0.62 if matched_intent else 0.0

    # Heading/topic alignment is intentionally stronger than repeated terms in
    # a long chunk. This prevents a complication chunk that lists many topics
    # from outranking the section actually requested by the user.
    score = (
        0.34 * intent_signal
        + 0.22 * max(expansion_signal, heading_expansion_signal)
        + 0.22 * max(term_coverage, min(1.0, heading_coverage * 1.35))
        + 0.12 * max(phrase_signal, heading_phrase_signal)
        + 0.10 * max(exact_phrase_signal, exact_heading_phrase_signal)
        + 0.10 * heading_coverage
        + 0.12 * max(topic_alias_signal, heading_topic_alias_signal)
    )
    if heading_intent or heading_terms or heading_expansion:
        score += 0.10
    if exact_phrase_signal or exact_heading_phrase_signal:
        score += 0.08
    if heading_topic_alias_signal:
        score += 0.16
    if topic_word_only and intent.name in {"treatment", "complications", "monitoring"}:
        score = min(score, 0.49)
    if any(marker in heading for marker in _LOW_DIRECTNESS_CONTEXT):
        score *= 0.40
    # A direct phrase such as “symptoms of hyperglycaemia” is stronger than an
    # incidental standalone occurrence of “symptoms” in the body.
    symptom_direct = intent.name == "symptoms" and any(
        phrase in normalized_content
        for phrase in ("symptoms of hyperglycaemia", "symptoms of hyperglycemia", "signs of hyperglycaemia", "signs of hyperglycemia")
    )
    symptom_structural = symptom_direct and bool(re.search(r"\b\d+\.\d+\s+hyperglycaemi", normalized_content))
    if symptom_direct:
        score = min(1.0, score + (0.28 if symptom_structural else 0.12))
    # If the requested intent is only mentioned incidentally in a long chunk,
    # cap it below the acceptance threshold. A direct phrase or topic heading
    # is required for symptoms and diagnosis-style answers.
    if intent.name == "symptoms" and not symptom_direct and not heading_intent:
        score = min(score, 0.28)
    if intent.name == "diagnosis" and not heading_intent and not any(term in normalized_content for term in ("diagnostic criteria", "diagnosis of type 2 diabetes", "screening for type 2 diabetes")):
        score = min(score, 0.28)
    if intent.name == "complications" and not heading_intent:
        score = min(score, 0.48)
    if intent.name == "complications" and not heading_intent and not any(term in normalized_content for term in ("diabetic retinopathy", "diabetic neuropathy", "gastroparesis", "diabetic foot")):
        score = min(score, 0.28)
    all_matches = sorted(set(matched_terms + heading_terms + matched_intent + heading_intent + matched_expansion + heading_expansion + phrases + heading_phrases))
    label = "high" if score >= 0.70 else "medium" if score >= 0.50 else "low" if score >= 0.30 else "insufficient"
    return round(min(1.0, score), 4), all_matches, label


def apply_intent_relevance(query: str, evidence: list, top_k: int, intent: QueryIntent | None = None) -> list:
    active_intent = intent or detect_query_intent(query)
    for item in evidence:
        raw_score = item.score if item.retrieval_score is None else item.retrieval_score
        calibrated, matches, label = relevance_for_chunk(
            query,
            item.chunk.content,
            active_intent,
            section=item.chunk.section,
            subsection=item.chunk.subsection,
        )
        item.retrieval_score = raw_score
        item.relevance_score = calibrated
        item.relevance_label = label
        item.matched_terms = matches
        item.score = calibrated
    ranked = sorted(
        evidence,
        key=lambda item: (-float(item.relevance_score or 0.0), -float(item.retrieval_score or 0.0), item.chunk.chunk_id),
    )[:top_k]
    for rank, item in enumerate(ranked, 1):
        item.rank = rank
    return ranked


def intent_label(intent: QueryIntent) -> str:
    return intent.name


def iter_intent_names() -> Iterable[str]:
    return _INTENT_PROFILES.keys()
