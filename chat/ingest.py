"""Ingest new documents into Harbor's dataset (story 6).

Two ingestion methods:

1. **File upload** -- a ``.txt``, ``.md``, ``.html`` or ``.json`` file.
2. **Web page scraping** -- fetch a public web page and keep its main text.

Both turn the input into dataset documents, add them to the dataset file
(``data/knowledge_base.json``), and reload the knowledge base. Every document
passes through the same cleaning (story 7) and validation (story 5) as the
file itself, so ingestion cannot load anything the dataset would reject.

Command line::

    python -m chat.ingest file notes/power-safety.md
    python -m chat.ingest file more_docs.json
    python -m chat.ingest url https://www.ready.gov/power-outages
    python -m chat.ingest url https://www.ready.gov/floods --keywords "flood insurance,sandbag"
    python -m chat.ingest file notes.txt --dry-run      # show what would be added

The admin page (``/admin/knowledge-base``) has the same two methods as forms.

Adding a document whose ``id`` already exists replaces that document, so
re-ingesting an updated page or file updates it instead of duplicating it.
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import os
import re
import socket
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from datetime import date
from html.parser import HTMLParser
from pathlib import Path

from chat.knowledge import KnowledgeBaseError, knowledge_base, validate
from chat.preprocess import clean_text, preprocess

USER_AGENT = "Harbor/1.0 (disaster-information assistant; educational)"
MAX_FETCH_BYTES = 2 * 1024 * 1024
CHUNK_CHARS = 6000
ALLOWED_FILE_TYPES = (".txt", ".md", ".markdown", ".html", ".htm", ".json")

_STOPWORDS = {
    "about", "after", "again", "also", "because", "been", "before", "being", "between",
    "both", "could", "does", "during", "each", "from", "have", "here", "into", "just",
    "keep", "know", "like", "make", "many", "more", "most", "much", "must", "need",
    "only", "other", "over", "should", "some", "such", "than", "that", "their", "them",
    "then", "there", "these", "they", "this", "those", "through", "under", "until",
    "very", "were", "what", "when", "where", "which", "while", "will", "with", "would",
    "your", "yours", "page", "home", "menu", "search", "click", "share", "read",
}


class IngestError(Exception):
    """Input could not be turned into documents. The message is safe to show."""


# ------------------------------------------------------------------ building documents


def make_documents(
    title: str,
    text: str,
    *,
    source: str | None = None,
    url: str | None = None,
    keywords: list[str] | None = None,
    doc_id: str | None = None,
) -> list[dict]:
    """Turn a title and plain text into one or more dataset documents.

    Long text is split at paragraph breaks into chunks of about CHUNK_CHARS, so
    each chunk can be retrieved and cited on its own.
    """
    title = clean_text(title or "").strip()
    body = clean_text(text or "", keep_paragraphs=True).strip()
    if not title:
        raise IngestError("A title is required.")
    if len(body) < 40:
        raise IngestError(f'"{title}" has too little text to be useful (under 40 characters).')

    base_id = doc_id or slugify(title)
    chunks = _chunk(body)
    documents = []
    for index, chunk in enumerate(chunks, start=1):
        part_title = title if len(chunks) == 1 else f"{title} (part {index} of {len(chunks)})"
        doc = {
            "id": base_id if len(chunks) == 1 else f"{base_id}-{index}",
            "title": part_title,
            "body": chunk,
            "keywords": _keywords(title, chunk, keywords),
            "updated": date.today().isoformat(),
        }
        if source:
            doc["source"] = source
        if url:
            doc["url"] = url
        documents.append(doc)
    return documents


def slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", clean_text(text).lower()).strip("-")
    slug = slug[:56].rstrip("-") or "document"
    if slug.startswith(("gap", "nws")):
        slug = "doc-" + slug
    return slug


def _chunk(body: str) -> list[str]:
    if len(body) <= CHUNK_CHARS:
        return [body]
    chunks, current = [], ""
    for paragraph in body.split("\n\n"):
        while len(paragraph) > CHUNK_CHARS:  # one huge paragraph: cut at a sentence end
            cut = paragraph.rfind(". ", 0, CHUNK_CHARS) + 1 or CHUNK_CHARS
            if current:
                chunks.append(current)
                current = ""
            chunks.append(paragraph[:cut].strip())
            paragraph = paragraph[cut:].strip()
        if current and len(current) + len(paragraph) + 2 > CHUNK_CHARS:
            chunks.append(current)
            current = paragraph
        else:
            current = f"{current}\n\n{paragraph}" if current else paragraph
    if current:
        chunks.append(current)
    return chunks


def _keywords(title: str, body: str, given: list[str] | None) -> list[str]:
    """Given keywords first, then the title and its word pairs, then frequent body words."""
    found: list[str] = []
    for keyword in given or []:
        keyword = clean_text(keyword).lower()
        if keyword:
            found.append(keyword)
    title_words = [w for w in re.findall(r"[a-z0-9]+", title.lower()) if len(w) > 2]
    if 1 < len(title_words) <= 6:
        found.append(" ".join(title_words))
    meaningful = [w for w in title_words if len(w) >= 4 and w not in _STOPWORDS]
    found.extend(f"{a} {b}" for a, b in zip(meaningful, meaningful[1:]))
    counts = Counter(
        w for w in re.findall(r"[a-z]{5,}", body.lower()) if w not in _STOPWORDS
    )
    found.extend(meaningful)
    found.extend(word for word, count in counts.most_common(6) if count >= 2)
    return list(dict.fromkeys(found))[:15] or [title.lower()]


# ------------------------------------------------------------------ method 1: files


def documents_from_file(filename: str, data: bytes, *, source: str | None = None,
                        keywords: list[str] | None = None) -> list[dict]:
    """Ingestion method 1: a text, markdown, HTML or JSON file."""
    name = Path(filename or "").name
    suffix = Path(name).suffix.lower()
    if suffix not in ALLOWED_FILE_TYPES:
        raise IngestError(f"Unsupported file type {suffix or '(none)'}. Use {', '.join(ALLOWED_FILE_TYPES)}.")
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise IngestError(f"{name} is not UTF-8 text.") from exc

    if suffix == ".json":
        return _documents_from_json(name, text)
    if suffix in (".html", ".htm"):
        page = parse_html(text)
        title = page["title"] or Path(name).stem
        return make_documents(title, page["text"], source=source or name, keywords=keywords)

    title, body = _split_title(text, fallback=Path(name).stem.replace("-", " ").replace("_", " "))
    if suffix in (".md", ".markdown"):
        title, body = _strip_markdown(title), _strip_markdown(body)
    return make_documents(title, body, source=source or name, keywords=keywords)


def _split_title(text: str, fallback: str) -> tuple[str, str]:
    """Use a leading markdown heading or a short first line as the title."""
    lines = text.strip().splitlines()
    if lines:
        first = lines[0].strip()
        heading = re.match(r"^#{1,6}\s+(.+)$", first)
        if heading:
            return heading.group(1).strip(), "\n".join(lines[1:])
        if 0 < len(first) <= 90 and not first.endswith((".", "!", "?")) and len(lines) > 1:
            return first, "\n".join(lines[1:])
    return fallback.strip().title() or "Untitled", text


def _strip_markdown(text: str) -> str:
    text = re.sub(r"^#{1,6}\s+", "", text, flags=re.MULTILINE)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"(\*\*|__|\*|_|`)", "", text)
    return re.sub(r"^\s*[-*+]\s+", "", text, flags=re.MULTILINE)


def _documents_from_json(name: str, text: str) -> list[dict]:
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise IngestError(f"{name} is not valid JSON (line {exc.lineno}): {exc.msg}") from exc
    if isinstance(data, dict) and isinstance(data.get("documents"), list):
        data = data["documents"]
    if isinstance(data, dict):
        data = [data]
    if not isinstance(data, list) or not data:
        raise IngestError(f'{name} must hold a document, a list of documents, or {{"documents": [...]}}.')
    documents = []
    for item in data:
        if not isinstance(item, dict):
            raise IngestError(f"{name}: every document must be an object.")
        doc = dict(item)
        if "id" not in doc and isinstance(doc.get("title"), str):
            doc["id"] = slugify(doc["title"])
        if "keywords" not in doc and isinstance(doc.get("title"), str) and isinstance(doc.get("body"), str):
            doc["keywords"] = _keywords(doc["title"], doc["body"], None)
        doc.setdefault("updated", date.today().isoformat())
        documents.append(doc)
    return documents


# ------------------------------------------------------------------ method 2: web pages


class _PageText(HTMLParser):
    """Collect a page's title and readable text, skipping navigation and scripts."""

    SKIP = {"script", "style", "noscript", "nav", "header", "footer", "aside", "form",
            "svg", "button", "select", "iframe", "template"}
    BLOCK = {"p", "div", "li", "h1", "h2", "h3", "h4", "h5", "h6", "tr", "section",
             "article", "main", "br", "blockquote", "pre", "dd", "dt", "td", "th"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.title = ""
        self.h1 = ""
        self._in_title = False
        self._in_h1 = False
        self._skip = 0
        self._main_depth = 0
        self.all_parts: list[str] = []
        self.main_parts: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self._skip += 1
        elif tag == "title":
            self._in_title = True
        elif tag == "h1":
            self._in_h1 = True
        attrs = dict(attrs)
        if tag in ("main", "article") or attrs.get("role") == "main":
            self._main_depth += 1
        if tag in self.BLOCK:
            self._add("\n\n")

    def handle_endtag(self, tag):
        if tag in self.SKIP and self._skip:
            self._skip -= 1
        elif tag == "title":
            self._in_title = False
        elif tag == "h1":
            self._in_h1 = False
        if tag in ("main", "article") and self._main_depth:
            self._main_depth -= 1
        if tag in self.BLOCK:
            self._add("\n\n")

    def handle_data(self, data):
        if self._in_title:
            self.title += data
            return
        if self._skip:
            return
        if self._in_h1 and not self.h1:
            self.h1 = data.strip()
        self._add(data)

    def _add(self, text):
        self.all_parts.append(text)
        if self._main_depth:
            self.main_parts.append(text)


def parse_html(html_text: str) -> dict:
    """Return {"title", "text"} for an HTML page, preferring its <main>/<article> content."""
    parser = _PageText()
    parser.feed(html_text)
    parser.close()
    main = "".join(parser.main_parts)
    text = main if len(main.strip()) >= 200 else "".join(parser.all_parts)
    title = parser.h1 or parser.title
    title = re.split(r"\s+[|\-–—]\s+", clean_text(title))[0] if title else ""
    # Drop very short lines (leftover link labels and buttons).
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text)]
    kept = [p for p in paragraphs if len(p.split()) >= 4]
    return {"title": title.strip(), "text": "\n\n".join(kept)}


def documents_from_url(url: str, *, keywords: list[str] | None = None,
                       timeout: float = 15.0) -> list[dict]:
    """Ingestion method 2: scrape a public web page."""
    url = (url or "").strip()
    _check_public_url(url)
    request = urllib.request.Request(
        url, headers={"User-Agent": USER_AGENT, "Accept": "text/html,text/plain"}, method="GET"
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            content_type = response.headers.get("Content-Type", "") if response.headers else ""
            raw = response.read(MAX_FETCH_BYTES + 1)
            final_url = response.geturl() if hasattr(response, "geturl") else url
    except urllib.error.HTTPError as exc:
        raise IngestError(f"The page returned HTTP {exc.code}.") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise IngestError(f"Could not reach the page: {getattr(exc, 'reason', exc)}") from exc
    if len(raw) > MAX_FETCH_BYTES:
        raise IngestError("The page is larger than 2 MB.")
    if content_type and not any(t in content_type for t in ("text/html", "text/plain", "xhtml")):
        raise IngestError(f"That URL is not a web page (it is {content_type.split(';')[0]}).")
    charset = "utf-8"
    match = re.search(r"charset=([\w-]+)", content_type or "")
    if match:
        charset = match.group(1)
    text = raw.decode(charset, errors="replace")
    final_url = final_url if isinstance(final_url, str) and final_url.startswith("http") else url
    host = urllib.parse.urlparse(final_url).hostname or "web page"

    if "text/plain" in (content_type or ""):
        title, body = _split_title(text, fallback=host)
    else:
        page = parse_html(text)
        title, body = page["title"] or host, page["text"]
    return make_documents(title, body, source=host.removeprefix("www."), url=final_url, keywords=keywords)


def _check_public_url(url: str) -> None:
    """Only fetch public http(s) pages, never this server or a private network."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise IngestError("Enter a full web address starting with https://")
    if os.environ.get("HARBOR_INGEST_ALLOW_PRIVATE") == "1":
        return
    try:
        infos = socket.getaddrinfo(parsed.hostname, parsed.port or 443)
    except socket.gaierror as exc:
        raise IngestError(f"Could not find the site {parsed.hostname}.") from exc
    for info in infos:
        address = ipaddress.ip_address(info[4][0])
        if not address.is_global:
            raise IngestError("That address points to a private or local network, which Harbor will not fetch.")


# ------------------------------------------------------------------ saving


def add_to_dataset(documents: list[dict], path: Path | None = None, *, dry_run: bool = False) -> dict:
    """Merge documents into the dataset file and reload.

    A document with an existing id replaces it. The whole merged dataset is
    cleaned and validated before anything is written; on any problem nothing
    changes. Returns {"added": [...], "updated": [...], "documents": total}.
    """
    path = Path(path) if path else knowledge_base.path
    try:
        current = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise IngestError(f"The dataset file {path} could not be read. Fix it first (python -m chat.knowledge check).") from exc
    if not isinstance(current, dict) or not isinstance(current.get("documents"), list):
        raise IngestError("The dataset file has the wrong shape. Fix it first (python -m chat.knowledge check).")

    existing = {doc.get("id"): index for index, doc in enumerate(current["documents"]) if isinstance(doc, dict)}
    merged = list(current["documents"])
    added, updated = [], []
    for doc in documents:
        doc_id = doc.get("id")
        if doc_id in existing:
            merged[existing[doc_id]] = doc
            updated.append(doc_id)
        else:
            existing[doc_id] = len(merged)
            merged.append(doc)
            added.append(doc_id)

    new_data = {**current, "documents": merged}
    cleaned, _changes = preprocess(new_data)
    _docs, problems = validate(cleaned)
    if problems:
        raise IngestError("Not added: " + "; ".join(problems))

    result = {"added": added, "updated": updated, "documents": len(merged), "path": str(path)}
    if dry_run:
        return result
    _write_atomic(path, new_data)
    if path == knowledge_base.path:
        status = knowledge_base.reload()
        if status["errors"]:
            raise IngestError("Saved, but reload failed: " + "; ".join(status["errors"]))
    return result


def _write_atomic(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temp_name = tempfile.mkstemp(dir=path.parent, prefix=".kb-", suffix=".json")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as out:
            json.dump(data, out, indent=2, ensure_ascii=False)
            out.write("\n")
        os.replace(temp_name, path)
    except BaseException:
        Path(temp_name).unlink(missing_ok=True)
        raise


# ------------------------------------------------------------------ command line


def _main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="python -m chat.ingest", description="Add documents to Harbor's dataset.")
    sub = parser.add_subparsers(dest="method", required=True)
    file_cmd = sub.add_parser("file", help="ingest a .txt, .md, .html or .json file")
    file_cmd.add_argument("path")
    file_cmd.add_argument("--source", help="who the information comes from")
    url_cmd = sub.add_parser("url", help="scrape a public web page")
    url_cmd.add_argument("url")
    for cmd in (file_cmd, url_cmd):
        cmd.add_argument("--keywords", help="extra comma-separated keywords")
        cmd.add_argument("--dry-run", action="store_true", help="show what would change without saving")
    args = parser.parse_args(argv)
    keywords = [k.strip() for k in (args.keywords or "").split(",") if k.strip()]

    try:
        if args.method == "file":
            path = Path(args.path)
            try:
                data = path.read_bytes()
            except OSError as exc:
                raise IngestError(f"Could not read {path}: {exc.strerror}") from exc
            documents = documents_from_file(path.name, data, source=args.source, keywords=keywords)
        else:
            documents = documents_from_url(args.url, keywords=keywords)
        result = add_to_dataset(documents, dry_run=args.dry_run)
    except (IngestError, KnowledgeBaseError) as exc:
        print(f"FAILED: {exc}")
        return 1

    verb = "Would add" if args.dry_run else "Added"
    for doc in documents:
        status = "updated" if doc["id"] in result["updated"] else "new"
        print(f"{verb} [{status}] {doc['id']}: {doc['title']} ({len(doc['body'])} chars)")
        print(f"    keywords: {', '.join(doc['keywords'][:8])}")
    print(f"Dataset now has {result['documents']} documents ({result['path']}).")
    return 0


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
