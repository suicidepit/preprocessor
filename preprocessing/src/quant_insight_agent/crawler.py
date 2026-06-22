from __future__ import annotations

import io
import re
from dataclasses import dataclass
from html.parser import HTMLParser
from typing import Any, cast
from urllib.parse import urljoin, urlparse
from urllib.request import Request, urlopen

try:
    from pypdf import PdfReader
except ImportError:  # pragma: no cover - optional dependency fallback
    PdfReader = None


USER_AGENT = "quant-insight-agent/0.1 (+https://local.dev)"
TEXT_TYPES = ("text/html", "text/plain", "application/xhtml+xml")
PDF_TYPES = ("application/pdf",)
TITLE_FALLBACK_RE = re.compile(r"[^A-Za-z0-9]+")
NOISE_ATTR_RE = re.compile(
    r"(nav|menu|footer|header|breadcrumb|social|share|cookie|consent|newsletter|search|login|signup|"
    r"locale|language|contact|career|sidebar|toolbar|promo|banner)",
    re.IGNORECASE,
)
CONTENT_ATTR_RE = re.compile(
    r"(article|content|main|body|post|story|rich-text|richtext|editorial|insight|publication|report)",
    re.IGNORECASE,
)
INLINE_SEPARATOR_TAGS = {"br"}
BLOCK_TAGS = {
    "p", "div", "article", "section", "li", "h1", "h2", "h3", "h4", "h5", "h6",
    "blockquote", "pre", "ul", "ol", "main",
}
NOISE_TAGS = {
    "script", "style", "noscript", "svg", "canvas", "iframe", "nav", "header", "footer",
    "aside", "form", "button", "select", "option",
}
ROLE_NOISE_VALUES = {
    "navigation", "search", "dialog", "banner", "contentinfo", "complementary",
}
CONTENT_TAGS = {"main", "article"}


class HTMLTextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._title_active = False
        self._title_parts: list[str] = []
        self._text_parts: list[str] = []
        self._preferred_text_parts: list[str] = []
        self._ignored_stack: list[bool] = []
        self._content_stack: list[bool] = []

    @staticmethod
    def _attrs_to_text(attrs: list[tuple[str, str | None]]) -> str:
        parts = []
        for key, value in attrs:
            if key in {"class", "id", "role", "aria-label", "data-testid"} and value:
                parts.append(value)
        return " ".join(parts)

    @staticmethod
    def _is_noise_container(tag: str, attrs: list[tuple[str, str | None]]) -> bool:
        if tag in NOISE_TAGS:
            return True
        attr_text = HTMLTextExtractor._attrs_to_text(attrs)
        if attr_text and NOISE_ATTR_RE.search(attr_text):
            return True
        role = dict(attrs).get("role", "")
        return role.lower() in ROLE_NOISE_VALUES

    @staticmethod
    def _is_content_container(tag: str, attrs: list[tuple[str, str | None]]) -> bool:
        if tag in CONTENT_TAGS:
            return True
        attr_text = HTMLTextExtractor._attrs_to_text(attrs)
        return bool(attr_text and CONTENT_ATTR_RE.search(attr_text))

    def _append_break(self) -> None:
        self._text_parts.append("\n")
        if any(self._content_stack):
            self._preferred_text_parts.append("\n")

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        parent_ignored = self._ignored_stack[-1] if self._ignored_stack else False
        is_ignored = parent_ignored or self._is_noise_container(tag, attrs)
        self._ignored_stack.append(is_ignored)

        parent_content = self._content_stack[-1] if self._content_stack else False
        is_content = not is_ignored and (parent_content or self._is_content_container(tag, attrs))
        self._content_stack.append(is_content)

        if tag == "title":
            self._title_active = True
        if tag in INLINE_SEPARATOR_TAGS or tag in BLOCK_TAGS:
            self._append_break()

    def handle_endtag(self, tag: str) -> None:
        if tag == "title":
            self._title_active = False
        if tag in BLOCK_TAGS:
            self._append_break()
        if self._ignored_stack:
            self._ignored_stack.pop()
        if self._content_stack:
            self._content_stack.pop()

    @staticmethod
    def _normalize_text_parts(parts: list[str]) -> str:
        text = " ".join(parts)
        text = re.sub(r"\s*\n\s*", "\n", text)
        text = re.sub(r"\n{2,}", "\n\n", text)
        text = re.sub(r"[ \t]{2,}", " ", text)
        lines = [line.strip() for line in text.splitlines()]

        filtered: list[str] = []
        seen: set[str] = set()
        for line in lines:
            if not line:
                continue
            lowered = line.lower()
            alpha_words = re.findall(r"[A-Za-z]{3,}", line)
            if len(line) > 180 and sum(1 for token in NOISE_ATTR_RE.findall(lowered)) >= 3:
                continue
            if len(alpha_words) < 2 and not re.search(r"[.!?:]$", line):
                continue
            normalized = re.sub(r"\s+", " ", lowered)
            if normalized in seen:
                continue
            seen.add(normalized)
            filtered.append(line)

        return "\n".join(filtered).strip()

    def handle_data(self, data: str) -> None:
        if self._ignored_stack and self._ignored_stack[-1]:
            return
        stripped = data.strip()
        if not stripped:
            return
        if self._title_active:
            self._title_parts.append(stripped)
        self._text_parts.append(stripped)
        if any(self._content_stack):
            self._preferred_text_parts.append(stripped)

    @property
    def title(self) -> str:
        return " ".join(self._title_parts).strip()

    @property
    def text(self) -> str:
        preferred = self._normalize_text_parts(self._preferred_text_parts)
        if len(preferred) >= 200:
            return preferred
        return self._normalize_text_parts(self._text_parts)


class HTMLLinkExtractor(HTMLParser):
    def __init__(self, base_url: str) -> None:
        super().__init__()
        self.base_url = base_url
        self.links: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag != "a":
            return
        href = dict(attrs).get("href")
        if not href:
            return
        full = urljoin(self.base_url, href)
        if full not in self.links:
            self.links.append(full)


@dataclass
class CrawlResult:
    url: str
    source_type: str
    content_type: str
    title: str
    text: str
    content_length: int


def _decode_body(raw_bytes: bytes, content_type: str) -> str:
    charset = "utf-8"
    match = re.search(r"charset=([A-Za-z0-9_\-]+)", content_type, re.IGNORECASE)
    if match:
        charset = match.group(1)
    return raw_bytes.decode(charset, errors="replace")


def _extract_html_text(raw_bytes: bytes, content_type: str) -> tuple[str, str]:
    parser = HTMLTextExtractor()
    parser.feed(_decode_body(raw_bytes, content_type))
    return parser.title, parser.text


def extract_links_from_html(base_url: str, raw_bytes: bytes, content_type: str) -> list[str]:
    parser = HTMLLinkExtractor(base_url)
    parser.feed(_decode_body(raw_bytes, content_type))
    return parser.links


def _extract_pdf_text(raw_bytes: bytes) -> tuple[str, str]:
    if PdfReader is None:
        raise RuntimeError("PDF crawling requires the optional dependency 'pypdf'. Install project dependencies first.")
    reader = PdfReader(io.BytesIO(raw_bytes))
    text_parts = []
    for page in reader.pages:
        text_parts.append(page.extract_text() or "")
    metadata = cast(Any, reader.metadata)
    title = ""
    if metadata:
        title = str(metadata.get("/Title", "")).strip()
    return title, "\n".join(part.strip() for part in text_parts if part.strip()).strip()


def _guess_title(url: str) -> str:
    parsed = urlparse(url)
    tail = parsed.path.rsplit("/", 1)[-1] or parsed.netloc
    normalized = TITLE_FALLBACK_RE.sub(" ", tail).strip()
    return normalized or url


def crawl_url(url: str, timeout: float = 20.0) -> CrawlResult:
    request = Request(url, headers={"User-Agent": USER_AGENT})
    with urlopen(request, timeout=timeout) as response:
        raw_bytes = response.read()
        content_type = response.headers.get_content_type()
        content_type_header = response.headers.get("Content-Type", content_type)

    if content_type in TEXT_TYPES:
        title, text = _extract_html_text(raw_bytes, content_type_header)
        source_type = "html"
    elif content_type in PDF_TYPES or url.lower().endswith(".pdf"):
        title, text = _extract_pdf_text(raw_bytes)
        source_type = "pdf"
    else:
        decoded = _decode_body(raw_bytes, content_type_header)
        title = ""
        text = decoded.strip()
        source_type = "text"

    if not title:
        title = _guess_title(url)

    return CrawlResult(
        url=url,
        source_type=source_type,
        content_type=content_type_header,
        title=title,
        text=text,
        content_length=len(raw_bytes),
    )


def fetch_url(url: str, timeout: float = 20.0) -> tuple[bytes, str]:
    request = Request(url, headers={"User-Agent": USER_AGENT})
    with urlopen(request, timeout=timeout) as response:
        raw_bytes = response.read()
        content_type = response.headers.get("Content-Type", response.headers.get_content_type())
    return raw_bytes, content_type


def discover_links(
    url: str,
    *,
    timeout: float = 20.0,
    allowed_domains: list[str] | None = None,
    include_patterns: list[str] | None = None,
    exclude_patterns: list[str] | None = None,
    max_links: int = 3,
) -> list[str]:
    raw_bytes, content_type = fetch_url(url, timeout=timeout)
    links = extract_links_from_html(url, raw_bytes, content_type)
    filtered = []
    for link in links:
        parsed = urlparse(link)
        if parsed.scheme not in {"http", "https"}:
            continue
        host = parsed.netloc.lower()
        if allowed_domains and not any(host == domain or host.endswith(f".{domain}") for domain in allowed_domains):
            continue
        lowered = link.lower()
        if include_patterns and not any(pattern.lower() in lowered for pattern in include_patterns):
            continue
        if exclude_patterns and any(pattern.lower() in lowered for pattern in exclude_patterns):
            continue
        if link not in filtered:
            filtered.append(link)
        if len(filtered) >= max_links:
            break
    return filtered
