from __future__ import annotations

import importlib.util
import math
import re
from functools import lru_cache
from collections import Counter

try:
    import spacy
    from spacy.language import Language
    from spacy.tokens import Doc
except ImportError:  # pragma: no cover - handled at runtime
    spacy = None
    Language = object  # type: ignore[assignment]
    Doc = object  # type: ignore[assignment]

ENTITY_RE = re.compile(r"\b(?:[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,3}|[A-Z]{2,}(?:\s+[A-Z]{2,})*)\b")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

MODEL_BY_LANGUAGE = {
    "en": "en_core_web_sm",
    "de": "de_core_news_sm",
}

CUSTOM_STOPWORDS = {
    "current", "recent", "based", "given",
}

POSITIVE_TERMS = {
    "attractive", "upside", "conviction", "opportunity", "improving", "resilient",
    "outperform", "bullish", "strong", "favorable", "favourable", "growth", "alpha",
    "pricing", "justified", "supportive", "positive", "constructive",
}

NEGATIVE_TERMS = {
    "overvalued", "drawdown", "headwind", "bearish", "deteriorating", "weakness",
    "expensive", "premium", "selloff", "compression", "compressed", "downside",
    "risk-off", "negative", "cautious", "volatility", "stress",
}

PREMIUM_POSITIVE_PATTERNS = (
    "premium pricing power",
    "premium growth",
    "premium brand",
    "justified premium",
)

PREMIUM_NEGATIVE_PATTERNS = (
    "trading at a premium",
    "premium valuation",
    "premium to nav",
    "risk premium compressed",
    "compression of risk premium",
)
MIN_DOC_ALPHA_WORDS = 40
MIN_DOC_CHARS = 200
MIN_CHUNK_ALPHA_WORDS = 8
MIN_LONG_CHUNK_ALPHA_WORDS = 20
TITLEISH_MAX_ALPHA_WORDS = 12
TITLEISH_PUNCTUATION_RE = re.compile(r"[.!?;:]$")


class DocumentQualityError(RuntimeError):
    pass


def clean_text(text: str) -> str:
    text = text.replace("\r", "\n")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _ensure_spacy_available() -> None:
    if spacy is None:
        raise RuntimeError(
            "spaCy is required for preprocessing. Install project dependencies and the spaCy language models first."
        )


def _model_installed(model_name: str) -> bool:
    return importlib.util.find_spec(model_name) is not None


@lru_cache(maxsize=4)
def get_nlp(language: str) -> Language:
    _ensure_spacy_available()
    model_name = MODEL_BY_LANGUAGE.get(language, MODEL_BY_LANGUAGE["en"])

    if _model_installed(model_name):
        return spacy.load(model_name)

    nlp = spacy.blank(language if language in MODEL_BY_LANGUAGE else "en")
    if "sentencizer" not in nlp.pipe_names:
        nlp.add_pipe("sentencizer")
    return nlp


def build_doc(text: str, language: str) -> Doc:
    return get_nlp(language)(text)


def sentence_split(text: str, language: str) -> list[str]:
    doc = build_doc(text, language)
    sentences = [sent.text.strip() for sent in doc.sents if sent.text.strip()]
    if sentences:
        return sentences
    return [part.strip() for part in SENTENCE_SPLIT_RE.split(text) if part.strip()]


def _normalize_token(token_text: str, lemma: str) -> str:
    value = (lemma or token_text).strip().lower()
    if value == "-pron-":
        return token_text.strip().lower()
    return value


def tokenize(text: str, language: str) -> list[str]:
    doc = build_doc(text, language)
    return [
        _normalize_token(token.text, token.lemma_)
        for token in doc
        if token.is_alpha
    ]


def extract_keywords(doc: Doc, limit: int = 10) -> list[str]:
    stopwords = set(get_nlp(doc.lang_).Defaults.stop_words) | CUSTOM_STOPWORDS
    filtered = []
    for token in doc:
        if not token.is_alpha or token.is_stop:
            continue
        normalized = _normalize_token(token.text, token.lemma_)
        if normalized in stopwords or len(normalized) <= 2:
            continue
        filtered.append(normalized)
    counts = Counter(filtered)
    return [word for word, _ in counts.most_common(limit)]


def extract_entities(doc: Doc, limit: int = 10) -> list[str]:
    entities = []
    seen = set()
    for ent in getattr(doc, "ents", []):
        candidate = ent.text.strip()
        if len(candidate) < 3:
            continue
        if candidate not in seen:
            seen.add(candidate)
            entities.append(candidate)
        if len(entities) >= limit:
            break
    if entities:
        return entities

    stopwords = set(get_nlp(doc.lang_).Defaults.stop_words)
    for match in ENTITY_RE.findall(doc.text):
        candidate = match.strip()
        if candidate.lower() in stopwords or len(candidate) < 3:
            continue
        if candidate not in seen:
            seen.add(candidate)
            entities.append(candidate)
        if len(entities) >= limit:
            break
    return entities


def _score_sentence(sentence: str, language: str) -> float:
    lowered = sentence.lower()
    score = 0.0

    for pattern in PREMIUM_NEGATIVE_PATTERNS:
        if pattern in lowered:
            score -= 1.5
    for pattern in PREMIUM_POSITIVE_PATTERNS:
        if pattern in lowered:
            score += 1.0

    tokens = tokenize(sentence, language)
    for token in tokens:
        if token in POSITIVE_TERMS:
            score += 1.0
        if token in NEGATIVE_TERMS:
            score -= 1.0

    if "premium" in tokens and not any(
        pattern in lowered for pattern in PREMIUM_POSITIVE_PATTERNS + PREMIUM_NEGATIVE_PATTERNS
    ):
        score -= 0.25

    return score


def _label_score(score: float) -> str:
    if score >= 1.5:
        return "bullish"
    if score <= -1.5:
        return "bearish"
    if score > 0.25:
        return "positive"
    if score < -0.25:
        return "cautious"
    return "neutral"


def _alpha_word_count(text: str) -> int:
    return len(re.findall(r"[A-Za-z]{2,}", text))


def _looks_like_title(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return True
    alpha_words = _alpha_word_count(stripped)
    if alpha_words == 0:
        return True
    if alpha_words > TITLEISH_MAX_ALPHA_WORDS:
        return False
    return TITLEISH_PUNCTUATION_RE.search(stripped) is None


def _is_useful_chunk(text: str) -> bool:
    stripped = text.strip()
    alpha_words = _alpha_word_count(stripped)
    if alpha_words < MIN_CHUNK_ALPHA_WORDS:
        return False
    if _looks_like_title(stripped):
        return alpha_words >= MIN_LONG_CHUNK_ALPHA_WORDS
    return True


def summarize_document(text: str, language: str = "en") -> dict[str, object]:
    cleaned = clean_text(text)
    doc = build_doc(cleaned, language)
    sentences = [sent.text.strip() for sent in doc.sents if sent.text.strip()]
    if not sentences:
        sentences = [cleaned] if cleaned else []

    chunks = []
    total_score = 0.0
    for sentence in sentences:
        if not _is_useful_chunk(sentence):
            continue
        score = _score_sentence(sentence, language)
        total_score += score
        chunks.append(
            {
                "chunk_index": len(chunks),
                "content": sentence,
                "sentiment_score": round(score, 3),
                "sentiment_label": _label_score(score),
            }
        )

    cleaned_chunks = "\n".join(str(chunk["content"]) for chunk in chunks).strip()
    doc_text_for_storage = cleaned_chunks or cleaned
    alpha_words = _alpha_word_count(doc_text_for_storage)
    has_long_chunk = any(_alpha_word_count(str(chunk["content"])) >= MIN_LONG_CHUNK_ALPHA_WORDS for chunk in chunks)
    if not chunks:
        raise DocumentQualityError("document did not contain any usable body-text chunks after filtering")
    if len(doc_text_for_storage) < MIN_DOC_CHARS and not has_long_chunk:
        raise DocumentQualityError(
            f"document too short after filtering ({len(doc_text_for_storage)} chars, {alpha_words} alpha words)"
        )
    if alpha_words < MIN_DOC_ALPHA_WORDS and not has_long_chunk:
        raise DocumentQualityError(
            f"document too thin after filtering ({len(doc_text_for_storage)} chars, {alpha_words} alpha words)"
        )

    tokens = [
        _normalize_token(token.text, token.lemma_)
        for token in build_doc(doc_text_for_storage, language)
        if token.is_alpha
    ]
    analysis_doc = build_doc(doc_text_for_storage, language)
    avg_score = total_score / max(len(chunks), 1)
    confidence = min(1.0, math.log(len(tokens) + 1, 20))
    adjusted_score = round(avg_score * confidence, 3)

    return {
        "cleaned_text": doc_text_for_storage,
        "keywords": extract_keywords(analysis_doc),
        "entities": extract_entities(analysis_doc),
        "sentiment_score": adjusted_score,
        "sentiment_label": _label_score(adjusted_score),
        "chunks": chunks,
    }
