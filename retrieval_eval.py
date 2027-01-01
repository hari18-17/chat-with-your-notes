"""Assignment 3: Document Retrieval Evaluation & Reusable RAG Core.

Zero-dependency implementation (Python standard library only) with optional
drop-in support for `pypdf` (PDF parsing) and `sentence-transformers`
(`all-MiniLM-L6-v2` neural embeddings) when those packages are installed.

Pipeline steps:
1. Extract text from a text-based PDF while preserving page numbers.
2. Create overlapping chunks with explicit page references.
3. Generate normalized dense vector embeddings (TF-IDF + Truncated SVD / LSA).
4. Retrieve top-k most relevant passages via cosine similarity for 10 questions.
5. Compare two chunk sizes (Small: 60w/15o vs. Large: 150w/30o).
6. Audit whether retrieved passages actually contain the answer (Hit@1, Hit@3,
   Full/Partial evidence coverage, and MRR), plus out-of-document abstention.

Usage:
    python retrieval_eval.py
"""

from __future__ import annotations

import csv
import json
import math
import re
import zlib
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

ROOT_DIR = Path(__file__).parent
DEFAULT_PDF = ROOT_DIR / "data" / "machine_learning_study_notes.pdf"
RESULTS_DIR = ROOT_DIR / "results"

ABSTENTION_MESSAGE = "I could not find this in the document"

# Function words excluded from similarity features and coverage checks.
STOPWORDS: Set[str] = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "between",
    "both", "by", "can", "could", "did", "do", "does", "during", "each",
    "for", "from", "has", "have", "having", "how", "if", "in", "into", "is",
    "it", "its", "many", "may", "might", "more", "most", "much", "must", "of",
    "on", "or", "other", "over", "same", "should", "since", "so", "some",
    "such", "than", "that", "the", "their", "them", "then", "there", "these",
    "they", "this", "those", "through", "to", "too", "under", "up", "used",
    "using", "very", "was", "were", "what", "when", "where", "which", "while",
    "who", "why", "will", "with", "would", "you", "your", "commonly", "typically",
    "usually", "main", "key", "terms", "instead", "before", "after", "about",
    "help", "make", "takes", "take", "does", "also", "often", "well", "good",
    "build", "building", "given", "show", "tell", "give", "list", "name",
    "called", "mean", "means", "purpose", "system", "model", "models",
    "values", "value", "type", "types", "kind", "ways", "way", "part", "parts",
}

# Light suffix normalizer so morphological variants align cleanly.
_SUFFIX_RULES: Tuple[Tuple[str, str, int], ...] = (
    ("izations", "iz", 4),
    ("ization", "iz", 4),
    ("ational", "at", 4),
    ("fulness", "ful", 4),
    ("iveness", "iv", 4),
    ("ousness", "ous", 4),
    ("bilities", "bl", 4),
    ("ability", "abl", 4),
    ("ibility", "ibl", 4),
    ("ements", "", 5),
    ("ement", "", 5),
    ("ments", "", 4),
    ("ment", "", 4),
    ("tions", "t", 4),
    ("tion", "t", 4),
    ("sions", "s", 4),
    ("sion", "s", 4),
    ("ities", "it", 4),
    ("ness", "", 4),
    ("ings", "", 4),
    ("ing", "", 4),
    ("ers", "", 4),
    ("ied", "y", 4),
    ("ies", "y", 4),
    ("ely", "e", 4),
    ("ly", "", 4),
    ("ed", "", 4),
    ("es", "", 4),
    ("s", "", 4),
)

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.\-'][a-z0-9]+)*", re.IGNORECASE)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class PageText:
    page: int
    text: str
    word_count: int
    char_count: int


@dataclass
class Chunk:
    chunk_id: str
    page: int
    chunk_index_on_page: int
    start_word: int
    end_word: int
    word_count: int
    char_count: int
    text: str


@dataclass
class RetrievalHit:
    rank: int
    chunk: Chunk
    dense_score: float
    tfidf_score: float
    token_overlap: float
    combined_score: float


@dataclass
class QuestionSpec:
    id: str
    question: str
    expected_page: int
    required_evidence_groups: List[List[str]]
    reference_answer: str
    category: str


# ---------------------------------------------------------------------------
# Step 1: PDF text extraction (pure-Python PDF 1.4 parser + optional pypdf)
# ---------------------------------------------------------------------------

def _unescape_pdf_literal(raw: bytes) -> str:
    """Decode a PDF literal string interior (handles escapes and octal codes)."""
    out = bytearray()
    i = 0
    n = len(raw)
    escapes = {
        ord("n"): ord("\n"),
        ord("r"): ord("\r"),
        ord("t"): ord("\t"),
        ord("b"): ord("\b"),
        ord("f"): ord("\f"),
        ord("("): ord("("),
        ord(")"): ord(")"),
        ord("\\"): ord("\\"),
    }
    while i < n:
        b = raw[i]
        if b == ord("\\") and i + 1 < n:
            nxt = raw[i + 1]
            if nxt in escapes:
                out.append(escapes[nxt])
                i += 2
            elif nxt in (ord("\r"), ord("\n")):
                i += 2
                if nxt == ord("\r") and i < n and raw[i] == ord("\n"):
                    i += 1
            elif ord("0") <= nxt <= ord("7"):
                oct_digits = bytes([nxt])
                i += 2
                for _ in range(2):
                    if i < n and ord("0") <= raw[i] <= ord("7"):
                        oct_digits += bytes([raw[i]])
                        i += 1
                    else:
                        break
                out.append(int(oct_digits, 8) & 0xFF)
            else:
                out.append(nxt)
                i += 2
        else:
            out.append(b)
            i += 1
    return out.decode("cp1252", errors="replace")


def _decode_pdf_hex(raw: bytes) -> str:
    cleaned = re.sub(rb"\s+", b"", raw)
    if len(cleaned) % 2 == 1:
        cleaned += b"0"
    try:
        data = bytes.fromhex(cleaned.decode("ascii"))
    except ValueError:
        return ""
    if data.startswith(b"\xfe\xff"):
        return data[2:].decode("utf-16-be", errors="replace")
    return data.decode("cp1252", errors="replace")


def _read_literal_string(stream: bytes, start: int) -> Tuple[bytes, int]:
    """Read balanced PDF literal string starting at '('."""
    i = start + 1
    depth = 1
    buf = bytearray()
    n = len(stream)
    while i < n and depth > 0:
        b = stream[i]
        if b == ord("\\") and i + 1 < n:
            buf.append(b)
            buf.append(stream[i + 1])
            i += 2
            continue
        if b == ord("("):
            depth += 1
        elif b == ord(")"):
            depth -= 1
            if depth == 0:
                return bytes(buf), i + 1
        buf.append(b)
        i += 1
    return bytes(buf), i


def _extract_text_from_content_stream(stream: bytes) -> List[str]:
    """Extract ordered text lines from a decoded PDF content stream."""
    lines: List[str] = []
    current_parts: List[str] = []
    last_y: Optional[float] = None
    in_text = False
    i = 0
    n = len(stream)
    operands: List[Tuple[str, object]] = []

    def flush_line() -> None:
        if current_parts:
            text = re.sub(r"[ \t]+", " ", "".join(current_parts)).strip()
            if text:
                lines.append(text)
            current_parts.clear()

    def push_text_piece(piece: str, add_space_hint: bool = False) -> None:
        if not piece:
            return
        if add_space_hint and current_parts and not current_parts[-1].endswith(" ") and not piece.startswith(" "):
            current_parts.append(" ")
        current_parts.append(piece)

    while i < n:
        b = stream[i]
        if b in b" \t\r\n\x00\x0c":
            i += 1
            continue
        if b == ord("%"):
            while i < n and stream[i] not in b"\r\n":
                i += 1
            continue
        if b == ord("("):
            raw_str, i = _read_literal_string(stream, i)
            operands.append(("str", _unescape_pdf_literal(raw_str)))
            continue
        if b == ord("<"):
            if i + 1 < n and stream[i + 1] == ord("<"):
                i += 2
                continue
            end = stream.find(b">", i + 1)
            if end == -1:
                break
            operands.append(("str", _decode_pdf_hex(stream[i + 1:end])))
            i = end + 1
            continue
        if b == ord(">"):
            i += 2 if (i + 1 < n and stream[i + 1] == ord(">")) else 1
            continue
        if b == ord("["):
            i += 1
            arr_items: List[Tuple[str, object]] = []
            while i < n and stream[i] != ord("]"):
                cb = stream[i]
                if cb in b" \t\r\n":
                    i += 1
                elif cb == ord("("):
                    raw_str, i = _read_literal_string(stream, i)
                    arr_items.append(("str", _unescape_pdf_literal(raw_str)))
                elif cb == ord("<"):
                    end = stream.find(b">", i + 1)
                    if end == -1:
                        break
                    arr_items.append(("str", _decode_pdf_hex(stream[i + 1:end])))
                    i = end + 1
                else:
                    start = i
                    while i < n and stream[i] not in b" \t\r\n[]()<>":
                        i += 1
                    tok = stream[start:i].decode("ascii", errors="ignore")
                    try:
                        arr_items.append(("num", float(tok)))
                    except ValueError:
                        pass
            i += 1  # consume ']'
            operands.append(("arr", arr_items))
            continue

        # Read token (number, name, or operator)
        start = i
        while i < n and stream[i] not in b" \t\r\n()<>[]/%":
            i += 1
        if start == i:
            i += 1
            continue
        tok = stream[start:i].decode("ascii", errors="ignore")

        if tok == "BT":
            in_text = True
            operands.clear()
        elif tok == "ET":
            in_text = False
            operands.clear()
        elif in_text and tok == "Tm" and len(operands) >= 6:
            try:
                y_val = float(operands[-1][1])  # type: ignore[arg-type]
                if last_y is not None and abs(y_val - last_y) > 2.0:
                    flush_line()
                last_y = y_val
            except (TypeError, ValueError):
                pass
            operands.clear()
        elif in_text and tok in ("Td", "TD") and len(operands) >= 2:
            try:
                dy = float(operands[-1][1])  # type: ignore[arg-type]
                if abs(dy) > 2.0:
                    flush_line()
                if last_y is not None:
                    last_y += dy
            except (TypeError, ValueError):
                pass
            operands.clear()
        elif in_text and tok == "T*":
            flush_line()
            operands.clear()
        elif in_text and tok == "Tj" and operands:
            kind, val = operands[-1]
            if kind == "str":
                push_text_piece(str(val), add_space_hint=True)
            operands.clear()
        elif in_text and tok in ("'", '"') and operands:
            flush_line()
            kind, val = operands[-1]
            if kind == "str":
                push_text_piece(str(val))
            operands.clear()
        elif in_text and tok == "TJ" and operands:
            kind, val = operands[-1]
            if kind == "arr":
                for item_kind, item_val in val:  # type: ignore[misc]
                    if item_kind == "str":
                        push_text_piece(str(item_val))
                    elif item_kind == "num" and float(item_val) < -180.0:
                        push_text_piece(" ")
            operands.clear()
        elif tok in ("Tf", "TL", "Tc", "Tw", "Tz", "Tr", "Ts", "rg", "RG", "g", "G", "w", "m", "l", "re", "f", "S", "s", "q", "Q", "cm"):
            operands.clear()
        else:
            try:
                operands.append(("num", float(tok)))
            except ValueError:
                operands.append(("tok", tok))
                if len(operands) > 12:
                    operands.clear()

    flush_line()
    return lines


def _parse_pdf_objects(pdf_bytes: bytes) -> Dict[int, bytes]:
    """Extract all top-level indirect objects (`N G obj ... endobj`)."""
    objects: Dict[int, bytes] = {}
    pattern = re.compile(rb"(\d+)\s+(\d+)\s+obj\b(.*?)endobj", re.DOTALL)
    for match in pattern.finditer(pdf_bytes):
        obj_id = int(match.group(1))
        objects[obj_id] = match.group(3)
    return objects


def _decode_obj_stream(obj_body: bytes) -> bytes:
    """Extract and optionally FlateDecode-decompress a PDF stream object."""
    m = re.search(rb"stream\r?\n(.*?)\r?\nendstream", obj_body, re.DOTALL)
    if not m:
        m = re.search(rb"stream\r?\n(.*?)endstream", obj_body, re.DOTALL)
    if not m:
        return b""
    raw = m.group(1)
    header = obj_body[:m.start()]
    if b"/FlateDecode" in header:
        try:
            return zlib.decompress(raw)
        except zlib.error:
            return zlib.decompress(raw.rstrip(b"\r\n"))
    return raw


def _collect_page_ids(objects: Dict[int, bytes], node_id: int) -> List[int]:
    """Recursively collect /Page object IDs in reading order from /Pages tree."""
    body = objects.get(node_id, b"")
    if re.search(rb"/Type\s*/Page\b(?!s)", body):
        return [node_id]
    kids_match = re.search(rb"/Kids\s*\[(.*?)\]", body, re.DOTALL)
    if not kids_match:
        return []
    result: List[int] = []
    for ref in re.finditer(rb"(\d+)\s+\d+\s+R", kids_match.group(1)):
        result.extend(_collect_page_ids(objects, int(ref.group(1))))
    return result


def _extract_text_builtin(pdf_path: Path) -> List[Tuple[int, List[str]]]:
    """Pure-Python PDF 1.4 text extractor returning [(page_num, [lines...]), ...]."""
    pdf_bytes = pdf_path.read_bytes()
    if not pdf_bytes.startswith(b"%PDF-"):
        raise ValueError(f"Not a valid PDF file: {pdf_path}")

    objects = _parse_pdf_objects(pdf_bytes)
    root_match = re.search(rb"/Root\s+(\d+)\s+\d+\s+R", pdf_bytes)
    page_ids: List[int] = []
    if root_match:
        catalog = objects.get(int(root_match.group(1)), b"")
        pages_match = re.search(rb"/Pages\s+(\d+)\s+\d+\s+R", catalog)
        if pages_match:
            page_ids = _collect_page_ids(objects, int(pages_match.group(1)))

    if not page_ids:
        page_ids = [
            oid for oid, body in sorted(objects.items())
            if re.search(rb"/Type\s*/Page\b(?!s)", body)
        ]

    pages_lines: List[Tuple[int, List[str]]] = []
    for page_num, pid in enumerate(page_ids, start=1):
        pbody = objects[pid]
        content_ids: List[int] = []
        arr_match = re.search(rb"/Contents\s*\[(.*?)\]", pbody, re.DOTALL)
        if arr_match:
            content_ids = [int(m.group(1)) for m in re.finditer(rb"(\d+)\s+\d+\s+R", arr_match.group(1))]
        else:
            single_match = re.search(rb"/Contents\s+(\d+)\s+\d+\s+R", pbody)
            if single_match:
                content_ids = [int(single_match.group(1))]

        page_lines: List[str] = []
        for cid in content_ids:
            decoded = _decode_obj_stream(objects.get(cid, b""))
            if decoded:
                page_lines.extend(_extract_text_from_content_stream(decoded))
        pages_lines.append((page_num, page_lines))

    return pages_lines


def _strip_boilerplate_lines(pages_lines: List[Tuple[int, List[str]]]) -> List[Tuple[int, List[str]]]:
    """Remove repeated running headers/footers (lines occurring on >=50% of pages or 'Page X of Y')."""
    if len(pages_lines) < 3:
        return pages_lines
    line_doc_freq: Counter[str] = Counter()
    for _, lines in pages_lines:
        for line in set(lines):
            line_doc_freq[line] += 1
    threshold = max(2, math.ceil(0.5 * len(pages_lines)))
    page_counter_re = re.compile(r"^page\s+\d+\s+of\s+\d+$", re.IGNORECASE)
    module_banner_re = re.compile(r"^.*\|\s*module\s+\d+\b", re.IGNORECASE)

    cleaned: List[Tuple[int, List[str]]] = []
    for page_num, lines in pages_lines:
        kept = [
            ln for ln in lines
            if line_doc_freq[ln] < threshold
            and not page_counter_re.match(ln.strip())
            and not module_banner_re.match(ln.strip())
        ]
        cleaned.append((page_num, kept))
    return cleaned


def extract_text_from_pdf(
    pdf_path: Path | str,
    backend: str = "auto",
    strip_running_headers: bool = True,
) -> Tuple[List[PageText], str]:
    """Extract text page-by-page from a text-based PDF.

    Returns `(pages, used_backend)`.
    """
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF file not found: {path}")

    used_backend = "builtin"
    pages_lines: List[Tuple[int, List[str]]]

    if backend in ("auto", "pypdf"):
        try:
            from pypdf import PdfReader  # type: ignore[import-not-found]
            reader = PdfReader(str(path))
            pages_lines = []
            for idx, page in enumerate(reader.pages, start=1):
                raw_text = page.extract_text() or ""
                lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
                pages_lines.append((idx, lines))
            used_backend = "pypdf"
        except ImportError:
            if backend == "pypdf":
                raise
            pages_lines = _extract_text_builtin(path)
    else:
        pages_lines = _extract_text_builtin(path)

    if strip_running_headers:
        pages_lines = _strip_boilerplate_lines(pages_lines)

    result: List[PageText] = []
    for page_num, lines in pages_lines:
        text = re.sub(r"\s+", " ", " ".join(lines)).strip()
        if text:
            result.append(
                PageText(
                    page=page_num,
                    text=text,
                    word_count=len(text.split()),
                    char_count=len(text),
                )
            )
    if not result:
        raise ValueError(
            f"No selectable text could be extracted from {path}. "
            "Ensure the PDF is text-based (not a scanned image)."
        )
    return result, used_backend


# ---------------------------------------------------------------------------
# Step 2: Page-preserving overlapping chunking
# ---------------------------------------------------------------------------

def create_chunks(
    pages: Sequence[PageText],
    chunk_size: int = 60,
    overlap: int = 15,
    prefix: str = "c",
) -> List[Chunk]:
    """Split each page into overlapping word-window chunks with page references."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must satisfy 0 <= overlap < chunk_size")

    step = chunk_size - overlap
    chunks: List[Chunk] = []

    for p in pages:
        words = p.text.split()
        if not words:
            continue
        start = 0
        idx_on_page = 1
        while start < len(words):
            end = min(start + chunk_size, len(words))
            window_words = words[start:end]
            chunk_text = " ".join(window_words)
            chunks.append(
                Chunk(
                    chunk_id=f"{prefix}_p{p.page:02d}_c{idx_on_page:02d}",
                    page=p.page,
                    chunk_index_on_page=idx_on_page,
                    start_word=start,
                    end_word=end,
                    word_count=len(window_words),
                    char_count=len(chunk_text),
                    text=chunk_text,
                )
            )
            if end == len(words):
                break
            start += step
            idx_on_page += 1

    return chunks


# ---------------------------------------------------------------------------
# Step 3: Tokenization & Dense Vector Embeddings (TF-IDF + Truncated SVD / LSA)
# ---------------------------------------------------------------------------

def stem_token(word: str) -> str:
    """Apply light deterministic suffix stripping while keeping short/numeric tokens intact."""
    w = word.lower().strip(".-'")
    if len(w) <= 3 or any(ch.isdigit() for ch in w):
        return w
    for suffix, replacement, min_stem_len in _SUFFIX_RULES:
        if w.endswith(suffix):
            candidate = w[:-len(suffix)] + replacement
            if len(candidate) >= min_stem_len:
                return candidate
    return w


def tokenize_content(text: str, include_bigrams: bool = False) -> List[str]:
    """Extract normalized content tokens (optionally adding adjacent word bigrams)."""
    raw_tokens = _TOKEN_RE.findall(text.lower())
    stems: List[str] = []
    for tok in raw_tokens:
        # Also split hyphenated words (e.g., "cross-validation" -> "cross", "validation")
        parts = [tok]
        if "-" in tok:
            parts.extend(p for p in tok.split("-") if p)
        for part in parts:
            if part in STOPWORDS:
                continue
            if len(part) == 1 and part not in {"k", "p", "r"}:
                continue
            stems.append(stem_token(part))

    if not include_bigrams:
        return stems

    # Use non-split sequential content stems for clean phrase bigrams
    base_stems = [
        stem_token(t) for t in raw_tokens
        if t not in STOPWORDS and (len(t) > 1 or t in {"k", "p", "r"})
    ]
    bigrams = [f"{base_stems[i]}_{base_stems[i + 1]}" for i in range(len(base_stems) - 1)]
    return stems + bigrams


def _normalize_vector(vec: List[float]) -> List[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm <= 1e-12:
        return [0.0 for _ in vec]
    return [v / norm for v in vec]


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return dot / (na * nb)


def sparse_cosine(a: Dict[str, float], b: Dict[str, float]) -> float:
    if not a or not b:
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    return sum(val * b.get(k, 0.0) for k, val in a.items())


def _jacobi_eigen_symmetric(matrix: List[List[float]], max_sweeps: int = 40, tol: float = 1e-10) -> Tuple[List[float], List[List[float]]]:
    """Exact symmetric eigendecomposition via Jacobi rotations (pure Python).

    Returns `(eigenvalues_desc, eigenvectors_as_columns_desc)`.
    """
    n = len(matrix)
    a = [row[:] for row in matrix]
    v = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]

    for _ in range(max_sweeps):
        # Find largest off-diagonal entry
        max_val = 0.0
        p = 0
        q = 1
        for i in range(n):
            row_i = a[i]
            for j in range(i + 1, n):
                val = abs(row_i[j])
                if val > max_val:
                    max_val = val
                    p, q = i, j
        if max_val < tol:
            break

        app = a[p][p]
        aqq = a[q][q]
        apq = a[p][q]
        if abs(apq) <= tol:
            continue

        tau = (aqq - app) / (2.0 * apq)
        t = math.copysign(1.0 / (abs(tau) + math.sqrt(1.0 + tau * tau)), tau) if tau != 0.0 else 1.0
        c = 1.0 / math.sqrt(1.0 + t * t)
        s = t * c

        a[p][p] = app - t * apq
        a[q][q] = aqq + t * apq
        a[p][q] = 0.0
        a[q][p] = 0.0

        for k in range(n):
            if k != p and k != q:
                akp = a[k][p]
                akq = a[k][q]
                a[k][p] = a[p][k] = c * akp - s * akq
                a[k][q] = a[q][k] = s * akp + c * akq

        for k in range(n):
            vkp = v[k][p]
            vkq = v[k][q]
            v[k][p] = c * vkp - s * vkq
            v[k][q] = s * vkp + c * vkq

    order = sorted(range(n), key=lambda idx: a[idx][idx], reverse=True)
    eigenvalues = [a[idx][idx] for idx in order]
    eigenvectors = [[v[row][col] for col in order] for row in range(n)]
    return eigenvalues, eigenvectors


class EmbeddingIndex:
    """Dense vector embedding index supporting TF-IDF+SVD (zero deps) or sentence-transformers."""

    def __init__(
        self,
        chunks: Sequence[Chunk],
        embedding_dim: int = 24,
        backend: str = "tfidf-svd",
        st_model_name: str = "all-MiniLM-L6-v2",
    ) -> None:
        self.chunks = list(chunks)
        self.backend = backend
        self.requested_dim = embedding_dim
        self.st_model_name = st_model_name
        self.st_model = None

        # Always compute normalized sparse TF-IDF for diagnostic transparency & abstention check
        self.vocab: Dict[str, int] = {}
        self.idf: Dict[str, float] = {}
        self.chunk_tfidf: List[Dict[str, float]] = []
        self._fit_tfidf()

        if backend == "sentence-transformers":
            from sentence_transformers import SentenceTransformer  # type: ignore[import-not-found]
            self.st_model = SentenceTransformer(st_model_name)
            texts = [c.text for c in self.chunks]
            raw_embs = self.st_model.encode(texts, normalize_embeddings=True)
            self.chunk_embeddings: List[List[float]] = [row.tolist() for row in raw_embs]
            self.embedding_dim = len(self.chunk_embeddings[0]) if self.chunk_embeddings else 0
            self.explained_variance_ratio = 1.0
            self._v_k: List[Dict[str, float]] = []
        else:
            self.backend = "tfidf-svd"
            self._fit_lsa(embedding_dim)

    def _fit_tfidf(self) -> None:
        n_docs = len(self.chunks)
        df: Counter[str] = Counter()
        doc_tfs: List[Counter[str]] = []

        for ch in self.chunks:
            toks = tokenize_content(ch.text, include_bigrams=True)
            counts = Counter(toks)
            doc_tfs.append(counts)
            for term in counts:
                df[term] += 1

        self.vocab = {term: idx for idx, term in enumerate(sorted(df.keys()))}
        self.idf = {
            term: math.log((1.0 + n_docs) / (1.0 + freq)) + 1.0
            for term, freq in df.items()
        }

        self.chunk_tfidf = []
        for counts in doc_tfs:
            vec: Dict[str, float] = {}
            for term, freq in counts.items():
                vec[term] = (1.0 + math.log(freq)) * self.idf[term]
            norm = math.sqrt(sum(v * v for v in vec.values()))
            if norm > 1e-12:
                vec = {t: v / norm for t, v in vec.items()}
            self.chunk_tfidf.append(vec)

    def _tfidf_encode_text(self, text: str) -> Dict[str, float]:
        counts = Counter(tokenize_content(text, include_bigrams=True))
        vec: Dict[str, float] = {}
        for term, freq in counts.items():
            if term in self.idf:
                vec[term] = (1.0 + math.log(freq)) * self.idf[term]
        norm = math.sqrt(sum(v * v for v in vec.values()))
        if norm > 1e-12:
            vec = {t: v / norm for t, v in vec.items()}
        return vec

    def _fit_lsa(self, target_dim: int) -> None:
        n = len(self.chunks)
        # Gram matrix G = M @ M^T (symmetric n x n)
        gram = [[0.0 for _ in range(n)] for _ in range(n)]
        for i in range(n):
            gram[i][i] = sparse_cosine(self.chunk_tfidf[i], self.chunk_tfidf[i])
            for j in range(i + 1, n):
                dot = sparse_cosine(self.chunk_tfidf[i], self.chunk_tfidf[j])
                gram[i][j] = gram[j][i] = dot

        eigvals, eigvecs = _jacobi_eigen_symmetric(gram)
        total_var = sum(max(0.0, ev) for ev in eigvals) or 1.0

        k = min(target_dim, max(1, sum(1 for ev in eigvals if ev > 1e-8)))
        kept_vals = [max(0.0, eigvals[i]) for i in range(k)]
        sigmas = [math.sqrt(ev) for ev in kept_vals]
        self.embedding_dim = k
        self.explained_variance_ratio = sum(kept_vals) / total_var

        # Right singular vectors V_k = M^T U_k Sigma_k^{-1} (stored sparsely per component)
        self._v_k = []
        for comp in range(k):
            inv_sigma = 1.0 / sigmas[comp]
            comp_vec: Dict[str, float] = {}
            for doc_idx in range(n):
                u_val = eigvecs[doc_idx][comp]
                if abs(u_val) < 1e-12:
                    continue
                weight = u_val * inv_sigma
                for term, tfidf_val in self.chunk_tfidf[doc_idx].items():
                    comp_vec[term] = comp_vec.get(term, 0.0) + weight * tfidf_val
            self._v_k.append(comp_vec)

        # Chunk dense embeddings: row i = normalized (U_k * Sigma_k)_i
        self.chunk_embeddings = []
        for doc_idx in range(n):
            raw = [eigvecs[doc_idx][comp] * sigmas[comp] for comp in range(k)]
            self.chunk_embeddings.append(_normalize_vector(raw))

    def embed_query(self, query: str) -> Tuple[List[float], Dict[str, float]]:
        q_tfidf = self._tfidf_encode_text(query)
        if self.backend == "sentence-transformers" and self.st_model is not None:
            q_emb = self.st_model.encode([query], normalize_embeddings=True)[0].tolist()
            return q_emb, q_tfidf
        # Project sparse TF-IDF query into exact LSA subspace: q_dense = q_tfidf^T V_k
        raw_proj = [
            sum(q_tfidf[t] * comp_vec.get(t, 0.0) for t in q_tfidf)
            for comp_vec in self._v_k
        ]
        return _normalize_vector(raw_proj), q_tfidf

    def retrieve(self, query: str, top_k: int = 3) -> List[RetrievalHit]:
        q_emb, q_tfidf = self.embed_query(query)
        q_unigrams = set(tokenize_content(query, include_bigrams=False))

        scored: List[RetrievalHit] = []
        for idx, chunk in enumerate(self.chunks):
            d_sim = cosine_similarity(q_emb, self.chunk_embeddings[idx])
            t_sim = sparse_cosine(q_tfidf, self.chunk_tfidf[idx])
            c_unigrams = set(tokenize_content(chunk.text, include_bigrams=False))
            overlap = len(q_unigrams & c_unigrams) / len(q_unigrams) if q_unigrams else 0.0
            # Hybrid score blends dense LSA semantic cosine with sparse TF-IDF cosine
            combined = 0.5 * max(0.0, d_sim) + 0.5 * max(0.0, t_sim)
            scored.append(
                RetrievalHit(
                    rank=0,
                    chunk=chunk,
                    dense_score=round(d_sim, 4),
                    tfidf_score=round(t_sim, 4),
                    token_overlap=round(overlap, 4),
                    combined_score=round(combined, 4),
                )
            )

        scored.sort(key=lambda h: (h.combined_score, h.tfidf_score, h.dense_score), reverse=True)
        top = scored[:top_k]
        for rank, hit in enumerate(top, start=1):
            hit.rank = rank
        return top


# ---------------------------------------------------------------------------
# Step 4 & 6: Evaluation dataset (10 in-document + 5 out-of-document questions)
# ---------------------------------------------------------------------------

EVAL_QUESTIONS: List[QuestionSpec] = [
    QuestionSpec(
        id="Q1",
        question="What dataset split ratio is commonly used for training, validation, and testing when building a machine learning model?",
        expected_page=1,
        required_evidence_groups=[["70%"], ["15%"], ["validation"], ["test"]],
        reference_answer="A common split ratio is 70% training, 15% validation, and 15% testing (or 90/5/5 and 98/1/1 for very large datasets).",
        category="Factual / Numeric",
    ),
    QuestionSpec(
        id="Q2",
        question="How does logistic regression convert linear scores into probabilities, and what decision threshold is used by default?",
        expected_page=2,
        required_evidence_groups=[["sigmoid"], ["0.50", "0.5"]],
        reference_answer="Logistic regression applies the sigmoid function sigma(z) = 1 / (1 + e^(-z)) to map scores into (0, 1) and uses a default decision threshold of 0.50.",
        category="Formula / Mechanism",
    ),
    QuestionSpec(
        id="Q3",
        question="Why is feature scaling important before running gradient descent on linear regression?",
        expected_page=2,
        required_evidence_groups=[["elongated", "contours"], ["slow", "oscillating", "unstable", "convergence"]],
        reference_answer="Without scaling, features on different numeric scales create elongated loss contours that cause slow, oscillating, or unstable convergence.",
        category="Conceptual / Why",
    ),
    QuestionSpec(
        id="Q4",
        question="What is the key difference between Random Forest and Gradient Boosting?",
        expected_page=3,
        required_evidence_groups=[["parallel", "bagging"], ["sequential", "residual"]],
        reference_answer="Random Forest builds independent trees in parallel (bagging) to reduce variance, while Gradient Boosting builds shallow trees sequentially to fit residual errors and reduce bias.",
        category="Comparison",
    ),
    QuestionSpec(
        id="Q5",
        question="What values of k are standard in k-fold cross-validation, and when should stratified splitting be used?",
        expected_page=4,
        required_evidence_groups=[["k = 5", "5"], ["k = 10", "10"], ["imbalanced"]],
        reference_answer="Standard choices are k = 5 or k = 10 folds, and stratified k-fold splitting should be used when class proportions are imbalanced.",
        category="Factual / Multi-part",
    ),
    QuestionSpec(
        id="Q6",
        question="How does L1 Lasso regularization differ from L2 Ridge regularization in terms of model weights?",
        expected_page=5,
        required_evidence_groups=[["zero", "sparsity"], ["shrink", "shrinks", "shrinkage"]],
        reference_answer="L1 (Lasso) adds absolute weight magnitudes and drives unimportant weights to exact zero (sparsity), while L2 (Ridge) adds squared weights to shrink large weights smoothly without zeroing them.",
        category="Comparison",
    ),
    QuestionSpec(
        id="Q7",
        question="What are the typical default beta1, beta2, and epsilon hyperparameter values for the Adam optimizer?",
        expected_page=5,
        required_evidence_groups=[["0.9"], ["0.999"], ["1e-8"]],
        reference_answer="Typical Adam defaults are beta1 = 0.9, beta2 = 0.999, and epsilon = 1e-8.",
        category="Factual / Numeric",
    ),
    QuestionSpec(
        id="Q8",
        question="Why can accuracy be misleading on imbalanced classification datasets, and which metrics should be preferred instead?",
        expected_page=6,
        required_evidence_groups=[["99%", "1%", "fraud", "imbalanced"], ["precision"], ["recall"], ["f1", "f1-score"]],
        reference_answer="A naive majority-class model can score 99% accuracy on 1% rare events while catching zero positives; Precision, Recall, F1-score, and PR-AUC should be preferred.",
        category="Multi-sentence",
    ),
    QuestionSpec(
        id="Q9",
        question="Which techniques help prevent vanishing or exploding gradients in deep neural networks?",
        expected_page=7,
        required_evidence_groups=[["relu"], ["xavier", "he"], ["normalization"], ["clipping"]],
        reference_answer="ReLU-family activations, Xavier/He initialization, batch or layer normalization, residual skip connections, and gradient clipping stabilize deep gradient flow.",
        category="List / Multi-fact",
    ),
    QuestionSpec(
        id="Q10",
        question="What are the four main stages of a Retrieval-Augmented Generation pipeline, and what should the system do when retrieved evidence is insufficient?",
        expected_page=8,
        required_evidence_groups=[["index"], ["retrieve"], ["augment"], ["generate"], ["i could not find this in the document"]],
        reference_answer="The four stages are index, retrieve, augment, and generate (with page citations). When evidence is insufficient, it must return 'I could not find this in the document'.",
        category="Multi-part / Process",
    ),
]

OUT_OF_DOCUMENT_QUESTIONS: List[str] = [
    "What is the capital city of France?",
    "Who won the 2022 FIFA World Cup final?",
    "How many minutes does it take to bake sourdough bread at 230 degrees Celsius?",
    "What were the main economic causes of the French Revolution in 1789?",
    "Which programming language was invented by Guido van Rossum for scripting?",
]


def check_evidence_coverage(text: str, groups: Sequence[Sequence[str]]) -> Tuple[int, int, List[str]]:
    """Return `(matched_groups, total_groups, missing_group_labels)` for a passage text."""
    low = text.lower()
    matched = 0
    missing: List[str] = []
    for group in groups:
        if any(kw.lower() in low for kw in group):
            matched += 1
        else:
            missing.append("/".join(group))
    return matched, len(groups), missing


# ---------------------------------------------------------------------------
# Grounded Extractive Answer Generator (Mini Project 3 core)
# ---------------------------------------------------------------------------

def _split_sentences(text: str) -> List[str]:
    """Split passage text into clean sentences without breaking decimals like 0.50."""
    # Insert sentence boundary before inline numbered section headers like '1.3 Title ...'
    raw = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(\"'])", text.strip())
    return [s.strip() for s in raw if len(s.strip().split()) >= 4]


_SECTION_HEADING_PREFIX_RE = re.compile(
    r"^(?:\d+\.\d+\s+(?:[A-Z][A-Za-z0-9,\-\(\)]*\s+){1,6})(?=(?:To|In|A|An|The|Despite|Instead|When|Small|Large|Single|Deep|During|For|Before|Underfitting|Overfitting|Expected|Regularization|Stochastic|Classification|Continuous|Long|Retrieval|Information|Linear|Logistic|Decision|Random|By|If|While|Both|This|These|Plotting|Modern|Machine|Key|Comparison|Diagnostic|Adam|Metric|Gradient|Four)\b)"
)


def _clean_display_sentence(sent: str) -> str:
    """Strip any stray leading inline section heading label so quoted prose reads cleanly."""
    cleaned = _SECTION_HEADING_PREFIX_RE.sub("", sent.strip())
    # Also handle page title glued before first sentence if preceded by module header
    cleaned = re.sub(r"^MACHINE LEARNING STUDY NOTES\s*\|\s*MODULE\s+\d+\s+", "", cleaned, flags=re.IGNORECASE)
    return cleaned.strip()


def answer_question(
    query: str,
    index: EmbeddingIndex,
    top_k: int = 3,
    min_combined_sim: float = 0.40,
    min_tfidf_sim: float = 0.14,
    min_token_overlap: float = 0.35,
    max_sentences: int = 3,
) -> Dict[str, object]:
    """Retrieve passages and generate a grounded answer with page citations or abstain."""
    cleaned_query = query.strip()
    if not cleaned_query:
        return {
            "question": query,
            "answer": ABSTENTION_MESSAGE,
            "abstained": True,
            "reason": "Empty question.",
            "source_pages": [],
            "sources": [],
            "top_combined_score": 0.0,
            "top_dense_score": 0.0,
            "top_tfidf_score": 0.0,
            "best_token_overlap": 0.0,
        }

    hits = index.retrieve(cleaned_query, top_k=top_k)
    if not hits:
        return {
            "question": cleaned_query,
            "answer": ABSTENTION_MESSAGE,
            "abstained": True,
            "reason": "No passages available in index.",
            "source_pages": [],
            "sources": [],
            "top_combined_score": 0.0,
            "top_dense_score": 0.0,
            "top_tfidf_score": 0.0,
            "best_token_overlap": 0.0,
        }

    top = hits[0]
    q_tokens = set(tokenize_content(cleaned_query, include_bigrams=False))
    combined_top_tokens: Set[str] = set()
    for h in hits:
        combined_top_tokens |= set(tokenize_content(h.chunk.text, include_bigrams=False))
    combined_overlap = len(q_tokens & combined_top_tokens) / len(q_tokens) if q_tokens else 0.0
    matched_count = len(q_tokens & combined_top_tokens)

    # Abstention guardrail: require sufficient semantic, lexical, AND content-token grounding
    insufficient_evidence = (
        top.combined_score < min_combined_sim
        or top.tfidf_score < min_tfidf_sim
        or combined_overlap < min_token_overlap
        or (len(q_tokens) >= 3 and matched_count < 2)
    )

    sources_summary = [
        {
            "rank": h.rank,
            "chunk_id": h.chunk.chunk_id,
            "page": h.chunk.page,
            "combined_score": h.combined_score,
            "dense_score": h.dense_score,
            "tfidf_score": h.tfidf_score,
            "token_overlap": h.token_overlap,
            "excerpt": h.chunk.text[:220] + ("..." if len(h.chunk.text) > 220 else ""),
        }
        for h in hits
    ]

    if insufficient_evidence:
        reasons = []
        if top.combined_score < min_combined_sim:
            reasons.append(f"combined_sim={top.combined_score:.3f} < {min_combined_sim}")
        if top.tfidf_score < min_tfidf_sim:
            reasons.append(f"tfidf_sim={top.tfidf_score:.3f} < {min_tfidf_sim}")
        if combined_overlap < min_token_overlap:
            reasons.append(f"token_overlap={combined_overlap:.2f} < {min_token_overlap}")
        if len(q_tokens) >= 3 and matched_count < 2:
            reasons.append(f"matched_tokens={matched_count} < 2")
        return {
            "question": cleaned_query,
            "answer": ABSTENTION_MESSAGE,
            "abstained": True,
            "reason": "; ".join(reasons),
            "source_pages": [],
            "sources": sources_summary,
            "top_combined_score": top.combined_score,
            "top_dense_score": top.dense_score,
            "top_tfidf_score": top.tfidf_score,
            "best_token_overlap": round(combined_overlap, 4),
        }

    # Rank unique, non-truncated sentences from top retrieved passages by query relevance
    seen_norms: List[str] = []
    candidates: List[Tuple[float, int, int, str]] = []  # (score, page, order, sentence)
    order = 0
    for h in hits:
        # Skip weakly related lower-rank chunks so answers stay tightly grounded on the right page
        if h.rank > 1 and h.dense_score < max(0.35, 0.55 * top.dense_score):
            continue
        raw_sents = _split_sentences(h.chunk.text)
        chunk_words = h.chunk.text.split()
        is_tail_cutoff = len(chunk_words) >= 120 and not h.chunk.text.rstrip().endswith((".", "!", "?"))
        for idx_s, raw_sent in enumerate(raw_sents):
            # Ignore incomplete trailing fragment when a chunk ends mid-sentence
            if is_tail_cutoff and idx_s == len(raw_sents) - 1:
                continue
            sent = _clean_display_sentence(raw_sent)
            norm_s = re.sub(r"\W+", "", sent.lower())
            if len(norm_s) < 20:
                continue
            if any(norm_s in existing or existing in norm_s for existing in seen_norms):
                continue
            s_toks = set(tokenize_content(sent, include_bigrams=False))
            if not s_toks:
                continue
            overlap_ratio = len(q_tokens & s_toks) / len(q_tokens) if q_tokens else 0.0
            # Light preference for sentences carrying real data numbers/formulas (excluding section numbers like 4.3)
            sent_no_sec = re.sub(r"^\d+\.\d+\s+", "", sent)
            numeric_bonus = 0.06 if any(ch.isdigit() for ch in sent_no_sec) else 0.0
            rank_bonus = 0.14 if h.rank == 1 else (0.05 if h.rank == 2 else 0.0)
            sent_score = 0.65 * overlap_ratio + 0.25 * max(0.0, h.dense_score) + rank_bonus + numeric_bonus
            # Skip sentences that share nothing with the query
            if overlap_ratio > 0.0:
                candidates.append((sent_score, h.chunk.page, order, sent))
                seen_norms.append(norm_s)
            order += 1

    candidates.sort(key=lambda item: item[0], reverse=True)
    selected = candidates[:max_sentences]
    # Reorder selected sentences by reading order (page, appearance order) for smooth prose
    selected.sort(key=lambda item: (item[1], item[2]))

    answer_parts: List[str] = []
    used_pages: List[int] = []
    for _, page_num, _, sent in selected:
        cleaned_sent = sent.rstrip()
        if cleaned_sent and cleaned_sent[-1] not in ".!?":
            cleaned_sent += "."
        answer_parts.append(f"{cleaned_sent} [Page {page_num}]")
        if page_num not in used_pages:
            used_pages.append(page_num)

    return {
        "question": cleaned_query,
        "answer": " ".join(answer_parts),
        "abstained": False,
        "reason": "Sufficient evidence found in retrieved passages.",
        "source_pages": sorted(used_pages),
        "sources": sources_summary,
        "top_combined_score": top.combined_score,
        "top_dense_score": top.dense_score,
        "top_tfidf_score": top.tfidf_score,
        "best_token_overlap": round(combined_overlap, 4),
    }


# ---------------------------------------------------------------------------
# Evaluation Runner & SVG Chart Builder
# ---------------------------------------------------------------------------

def evaluate_configuration(
    pages: Sequence[PageText],
    label: str,
    prefix: str,
    chunk_size: int,
    overlap: int,
    embedding_dim: int = 24,
    top_k: int = 3,
) -> Tuple[EmbeddingIndex, Dict[str, object]]:
    """Run full retrieval evaluation for a single chunking configuration."""
    chunks = create_chunks(pages, chunk_size=chunk_size, overlap=overlap, prefix=prefix)
    index = EmbeddingIndex(chunks, embedding_dim=embedding_dim, backend="tfidf-svd")

    question_rows: List[Dict[str, object]] = []
    page_hit1 = 0
    page_hit3 = 0
    full_ans1 = 0
    full_ans3 = 0
    partial_ans1 = 0
    partial_ans3 = 0
    reciprocal_ranks: List[float] = []
    top1_dense_scores: List[float] = []
    top1_tfidf_scores: List[float] = []
    top1_combined_scores: List[float] = []

    for q in EVAL_QUESTIONS:
        hits = index.retrieve(q.question, top_k=top_k)
        top1 = hits[0]
        top1_dense_scores.append(top1.dense_score)
        top1_tfidf_scores.append(top1.tfidf_score)
        top1_combined_scores.append(top1.combined_score)

        # Page hit check
        p1_ok = top1.chunk.page == q.expected_page
        p3_ok = any(h.chunk.page == q.expected_page for h in hits)
        if p1_ok:
            page_hit1 += 1
        if p3_ok:
            page_hit3 += 1

        # MRR based on first rank whose page matches AND contains at least half the required evidence
        rr = 0.0
        for h in hits:
            m_h, tot_h, _ = check_evidence_coverage(h.chunk.text, q.required_evidence_groups)
            if h.chunk.page == q.expected_page and m_h >= math.ceil(tot_h / 2):
                rr = 1.0 / h.rank
                break
        reciprocal_ranks.append(rr)

        # Evidence containment audit (Step 6)
        m1, tot, miss1 = check_evidence_coverage(top1.chunk.text, q.required_evidence_groups)
        combined_top3_text = " ".join(h.chunk.text for h in hits)
        m3, _, miss3 = check_evidence_coverage(combined_top3_text, q.required_evidence_groups)

        full1 = m1 == tot
        full3 = m3 == tot
        part1 = m1 > 0
        part3 = m3 > 0

        if full1:
            full_ans1 += 1
        if full3:
            full_ans3 += 1
        if part1:
            partial_ans1 += 1
        if part3:
            partial_ans3 += 1

        status1 = "Yes (Full)" if full1 else (f"Partial ({m1}/{tot})" if part1 else "No")
        status3 = "Yes (Full)" if full3 else (f"Partial ({m3}/{tot})" if part3 else "No")

        question_rows.append(
            {
                "question_id": q.id,
                "category": q.category,
                "question": q.question,
                "expected_page": q.expected_page,
                "top1_chunk_id": top1.chunk.chunk_id,
                "top1_page": top1.chunk.page,
                "top1_combined_score": top1.combined_score,
                "top1_dense_score": top1.dense_score,
                "top1_tfidf_score": top1.tfidf_score,
                "top1_token_overlap": top1.token_overlap,
                "top3_pages": [h.chunk.page for h in hits],
                "top3_chunk_ids": [h.chunk.chunk_id for h in hits],
                "top3_combined_scores": [h.combined_score for h in hits],
                "top3_dense_scores": [h.dense_score for h in hits],
                "page_hit_at_1": p1_ok,
                "page_hit_at_3": p3_ok,
                "answer_in_top1": status1,
                "answer_in_top1_matched": m1,
                "answer_in_top3": status3,
                "answer_in_top3_matched": m3,
                "evidence_groups_total": tot,
                "missing_in_top1": miss1,
                "missing_in_top3": miss3,
                "reciprocal_rank": round(rr, 4),
                "top1_excerpt": top1.chunk.text[:180] + ("..." if len(top1.chunk.text) > 180 else ""),
            }
        )

    n_q = len(EVAL_QUESTIONS)
    avg_words = round(sum(c.word_count for c in chunks) / len(chunks), 1)
    summary = {
        "config_label": label,
        "chunk_size_words": chunk_size,
        "overlap_words": overlap,
        "num_chunks": len(chunks),
        "avg_chunk_words": avg_words,
        "embedding_backend": index.backend,
        "embedding_dim": index.embedding_dim,
        "vocab_size": len(index.vocab),
        "explained_variance_ratio": round(index.explained_variance_ratio, 4),
        "page_hit_at_1": page_hit1,
        "page_hit_at_3": page_hit3,
        "full_answer_at_1": full_ans1,
        "full_answer_at_3": full_ans3,
        "partial_or_full_at_1": partial_ans1,
        "partial_or_full_at_3": partial_ans3,
        "total_questions": n_q,
        "mrr": round(sum(reciprocal_ranks) / n_q, 4),
        "mean_top1_combined_sim": round(sum(top1_combined_scores) / n_q, 4),
        "mean_top1_dense_sim": round(sum(top1_dense_scores) / n_q, 4),
        "mean_top1_tfidf_sim": round(sum(top1_tfidf_scores) / n_q, 4),
        "questions": question_rows,
    }
    return index, summary


def build_comparison_svg(small_summary: Dict[str, object], large_summary: Dict[str, object], ood_max_scores: List[float], out_path: Path) -> None:
    """Render a crisp two-panel SVG chart comparing chunk sizes and OOD separation."""
    w, h = 920, 390
    teal = "#0b7278"
    amber = "#d97706"
    slate = "#1f2937"
    muted = "#64748b"
    grid = "#e2e8f0"
    red = "#b91c1c"

    def esc(s: str) -> str:
        return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    svg: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" font-family="Segoe UI, Arial, sans-serif">',
        f'<rect width="{w}" height="{h}" fill="#ffffff" rx="8"/>',
        f'<text x="28" y="34" font-size="16" font-weight="700" fill="{slate}">Assignment 3: Chunk Size Comparison (60w/15o vs. 150w/30o)</text>',
        f'<text x="28" y="54" font-size="11.5" fill="{muted}">Dense TF-IDF + Truncated SVD (LSA, dim={small_summary["embedding_dim"]}) embeddings across 10 test questions on an 8-page PDF</text>',
        # Legend
        f'<rect x="650" y="24" width="12" height="12" rx="2" fill="{teal}"/>',
        f'<text x="668" y="34" font-size="11" fill="{slate}">Small (60w / 15o)</text>',
        f'<rect x="780" y="24" width="12" height="12" rx="2" fill="{amber}"/>',
        f'<text x="798" y="34" font-size="11" fill="{slate}">Large (150w / 30o)</text>',
    ]

    # Panel A: Aggregate retrieval metrics (percent scale 0..100%)
    p1_x, p1_y, p1_w, p1_h = 54, 96, 370, 224
    svg.append(f'<text x="{p1_x}" y="82" font-size="12.5" font-weight="600" fill="{slate}">A. Retrieval &amp; Answer Containment Metrics</text>')

    for tick in (0, 25, 50, 75, 100):
        yy = p1_y + p1_h - (tick / 100.0) * p1_h
        svg.append(f'<line x1="{p1_x}" y1="{yy:.1f}" x2="{p1_x + p1_w}" y2="{yy:.1f}" stroke="{grid}" stroke-width="1"/>')
        svg.append(f'<text x="{p1_x - 8}" y="{yy + 4:.1f}" font-size="10" text-anchor="end" fill="{muted}">{tick}%</text>')

    metrics = [
        ("Page\nHit@1", small_summary["page_hit_at_1"] * 10, large_summary["page_hit_at_1"] * 10),
        ("Page\nHit@3", small_summary["page_hit_at_3"] * 10, large_summary["page_hit_at_3"] * 10),
        ("Full Ans\n@1", small_summary["full_answer_at_1"] * 10, large_summary["full_answer_at_1"] * 10),
        ("Full Ans\n@3", small_summary["full_answer_at_3"] * 10, large_summary["full_answer_at_3"] * 10),
        ("MRR", round(float(small_summary["mrr"]) * 100, 1), round(float(large_summary["mrr"]) * 100, 1)),
    ]

    group_w = p1_w / len(metrics)
    bar_w = 22
    for i, (name, sv, lv) in enumerate(metrics):
        cx = p1_x + i * group_w + group_w / 2
        sh = (sv / 100.0) * p1_h
        lh = (lv / 100.0) * p1_h
        sx = cx - bar_w - 2
        lx = cx + 2
        sy = p1_y + p1_h - sh
        ly = p1_y + p1_h - lh
        svg.append(f'<rect x="{sx:.1f}" y="{sy:.1f}" width="{bar_w}" height="{sh:.1f}" rx="2" fill="{teal}"/>')
        svg.append(f'<text x="{sx + bar_w/2:.1f}" y="{sy - 5:.1f}" font-size="9.2" font-weight="600" text-anchor="middle" fill="{teal}">{sv:.0f}%</text>')
        svg.append(f'<rect x="{lx:.1f}" y="{ly:.1f}" width="{bar_w}" height="{lh:.1f}" rx="2" fill="{amber}"/>')
        svg.append(f'<text x="{lx + bar_w/2:.1f}" y="{ly - 5:.1f}" font-size="9.2" font-weight="600" text-anchor="middle" fill="{amber}">{lv:.0f}%</text>')
        for j, line in enumerate(name.split("\n")):
            svg.append(f'<text x="{cx:.1f}" y="{p1_y + p1_h + 17 + j*13}" font-size="10" text-anchor="middle" fill="{slate}">{esc(line)}</text>')

    # Panel B: Per-question Top-1 Hybrid Similarity + OOD max baseline
    p2_x, p2_y, p2_w, p2_h = 482, 96, 412, 224
    svg.append(f'<text x="{p2_x}" y="82" font-size="12.5" font-weight="600" fill="{slate}">B. Top-1 Hybrid Similarity (Q1–Q10 vs. OOD)</text>')

    for tick in (0.0, 0.25, 0.5, 0.75, 1.0):
        yy = p2_y + p2_h - tick * p2_h
        svg.append(f'<line x1="{p2_x}" y1="{yy:.1f}" x2="{p2_x + p2_w}" y2="{yy:.1f}" stroke="{grid}" stroke-width="1"/>')
        svg.append(f'<text x="{p2_x - 8}" y="{yy + 4:.1f}" font-size="10" text-anchor="end" fill="{muted}">{tick:.2f}</text>')

    # Abstention threshold line at 0.40
    th_y = p2_y + p2_h - 0.40 * p2_h
    svg.append(f'<line x1="{p2_x}" y1="{th_y:.1f}" x2="{p2_x + p2_w}" y2="{th_y:.1f}" stroke="{red}" stroke-dasharray="4,3" stroke-width="1.2"/>')
    svg.append(f'<text x="{p2_x + p2_w - 2}" y="{th_y - 4:.1f}" font-size="9" text-anchor="end" fill="{red}">min hybrid threshold (0.40)</text>')

    s_qs = small_summary["questions"]
    l_qs = large_summary["questions"]
    n_slots = 11  # Q1..Q10 + OOD
    slot_w = p2_w / n_slots
    bw2 = 12

    for i in range(10):
        cx = p2_x + i * slot_w + slot_w / 2
        sv = max(0.0, float(s_qs[i]["top1_combined_score"]))  # type: ignore[index]
        lv = max(0.0, float(l_qs[i]["top1_combined_score"]))  # type: ignore[index]
        sh = sv * p2_h
        lh = lv * p2_h
        svg.append(f'<rect x="{cx - bw2 - 1:.1f}" y="{p2_y + p2_h - sh:.1f}" width="{bw2}" height="{sh:.1f}" rx="1.5" fill="{teal}"/>')
        svg.append(f'<rect x="{cx + 1:.1f}" y="{p2_y + p2_h - lh:.1f}" width="{bw2}" height="{lh:.1f}" rx="1.5" fill="{amber}"/>')
        svg.append(f'<text x="{cx:.1f}" y="{p2_y + p2_h + 17}" font-size="9.5" text-anchor="middle" fill="{slate}">Q{i+1}</text>')

    # OOD max score bar
    ood_max = max(ood_max_scores) if ood_max_scores else 0.0
    cx = p2_x + 10 * slot_w + slot_w / 2
    oh = max(0.0, min(1.0, ood_max)) * p2_h
    svg.append(f'<rect x="{cx - 9:.1f}" y="{p2_y + p2_h - oh:.1f}" width="18" height="{oh:.1f}" rx="2" fill="{red}" opacity="0.82"/>')
    svg.append(f'<text x="{cx:.1f}" y="{p2_y + p2_h - oh - 4:.1f}" font-size="9" font-weight="600" text-anchor="middle" fill="{red}">{ood_max:.2f}</text>')
    svg.append(f'<text x="{cx:.1f}" y="{p2_y + p2_h + 17}" font-size="9.2" font-weight="600" text-anchor="middle" fill="{red}">OOD</text>')
    svg.append(f'<text x="{cx:.1f}" y="{p2_y + p2_h + 29}" font-size="8.2" text-anchor="middle" fill="{muted}">(max)</text>')

    # Footer note
    svg.append(
        f'<text x="28" y="{h - 14}" font-size="10" fill="{muted}">'
        f'Source: data/machine_learning_study_notes.pdf (8 pages)  |  Small: {small_summary["num_chunks"]} chunks  |  '
        f'Large: {large_summary["num_chunks"]} chunks  |  Hybrid = 0.5*Dense(LSA) + 0.5*TF-IDF; abstention also enforces TF-IDF &gt;= 0.14 &amp; overlap &gt;= 0.35.</text>'
    )
    svg.append("</svg>")
    out_path.write_text("\n".join(svg), encoding="utf-8")


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if not DEFAULT_PDF.exists():
        raise FileNotFoundError(
            f"Sample PDF missing at {DEFAULT_PDF}. Run `python generate_sample_pdf.py` first."
        )

    # Step 1: Extract text
    pages, pdf_backend = extract_text_from_pdf(DEFAULT_PDF, backend="auto", strip_running_headers=True)
    total_words = sum(p.word_count for p in pages)
    print(f"[Step 1] Extracted {len(pages)} pages ({total_words:,} words) using backend='{pdf_backend}'")

    # Steps 2–6: Evaluate Small vs. Large chunk sizes (dim=16 ensures true low-rank compression on both)
    small_index, small_summary = evaluate_configuration(
        pages, label="Small (60w / 15o)", prefix="s", chunk_size=60, overlap=15, embedding_dim=16, top_k=3
    )
    large_index, large_summary = evaluate_configuration(
        pages, label="Large (150w / 30o)", prefix="l", chunk_size=150, overlap=30, embedding_dim=16, top_k=3
    )

    print(
        f"[Step 2–3] Small: {small_summary['num_chunks']} chunks (avg {small_summary['avg_chunk_words']}w), "
        f"vocab={small_summary['vocab_size']}, SVD dim={small_summary['embedding_dim']} "
        f"(var={small_summary['explained_variance_ratio']:.1%})"
    )
    print(
        f"[Step 2–3] Large: {large_summary['num_chunks']} chunks (avg {large_summary['avg_chunk_words']}w), "
        f"vocab={large_summary['vocab_size']}, SVD dim={large_summary['embedding_dim']} "
        f"(var={large_summary['explained_variance_ratio']:.1%})"
    )

    # Print side-by-side summary
    print("\n=== Chunk Size Comparison (10 Questions) ===")
    print(f"{'Metric':<28} {'Small (60w/15o)':>16} {'Large (150w/30o)':>18}")
    print("-" * 64)
    print(f"{'Total chunks':<28} {small_summary['num_chunks']:>16} {large_summary['num_chunks']:>18}")
    print(f"{'Page Hit@1':<28} {small_summary['page_hit_at_1']:>14}/10 {large_summary['page_hit_at_1']:>16}/10")
    print(f"{'Page Hit@3':<28} {small_summary['page_hit_at_3']:>14}/10 {large_summary['page_hit_at_3']:>16}/10")
    print(f"{'Full Answer in Top-1':<28} {small_summary['full_answer_at_1']:>14}/10 {large_summary['full_answer_at_1']:>16}/10")
    print(f"{'Full Answer in Top-3':<28} {small_summary['full_answer_at_3']:>14}/10 {large_summary['full_answer_at_3']:>16}/10")
    print(f"{'MRR (page + >=50% evidence)':<28} {small_summary['mrr']:>16.4f} {large_summary['mrr']:>18.4f}")
    print(f"{'Mean Top-1 Hybrid Sim':<28} {small_summary['mean_top1_combined_sim']:>16.4f} {large_summary['mean_top1_combined_sim']:>18.4f}")
    print(f"{'Mean Top-1 Dense Sim':<28} {small_summary['mean_top1_dense_sim']:>16.4f} {large_summary['mean_top1_dense_sim']:>18.4f}")
    print(f"{'Mean Top-1 TF-IDF Sim':<28} {small_summary['mean_top1_tfidf_sim']:>16.4f} {large_summary['mean_top1_tfidf_sim']:>18.4f}")

    # Pick better-performing chunk size for Mini Project 3 QA demo (tie-break: Full Answer@3, then Full Answer@1, then MRR)
    def score_key(s: Dict[str, object]) -> Tuple[int, int, float]:
        return (int(s["full_answer_at_3"]), int(s["full_answer_at_1"]), float(s["mrr"]))  # type: ignore[arg-type]

    best_index, best_summary = (
        (large_index, large_summary) if score_key(large_summary) >= score_key(small_summary) else (small_index, small_summary)
    )
    print(f"\n[Mini Project 3] Selected index for Q&A: {best_summary['config_label']}")

    # Run sample Q&A on all 10 in-document + 5 out-of-document questions
    in_doc_qa = [
        {
            "id": q.id,
            "expected_page": q.expected_page,
            "reference_answer": q.reference_answer,
            **answer_question(q.question, best_index, top_k=3),
        }
        for q in EVAL_QUESTIONS
    ]
    ood_qa = [
        {
            "id": f"OOD{i}",
            **answer_question(q, best_index, top_k=3),
        }
        for i, q in enumerate(OUT_OF_DOCUMENT_QUESTIONS, start=1)
    ]

    in_doc_answered = sum(1 for row in in_doc_qa if not row["abstained"])
    ood_abstained = sum(1 for row in ood_qa if row["abstained"])
    print(f"[Mini Project 3] In-document answered: {in_doc_answered}/10 | Out-of-document abstained: {ood_abstained}/5")

    print("\n=== Per-Question Retrieval Audit ===")
    for sq, lq in zip(small_summary["questions"], large_summary["questions"]):  # type: ignore[arg-type]
        print(
            f"{sq['question_id']} (Exp p.{sq['expected_page']}) | "
            f"Small: p.{sq['top1_page']} (h={sq['top1_combined_score']:.3f}) T1={sq['answer_in_top1']} T3={sq['answer_in_top3']} | "
            f"Large: p.{lq['top1_page']} (h={lq['top1_combined_score']:.3f}) T1={lq['answer_in_top1']} T3={lq['answer_in_top3']}"
        )

    print("\n=== Out-of-Document Abstention Test ===")
    for row in ood_qa:
        print(
            f"{row['id']}: hybrid={row['top_combined_score']:.3f}, dense={row['top_dense_score']:.3f}, "
            f"tfidf={row['top_tfidf_score']:.3f}, overlap={row['best_token_overlap']:.2f} -> {row['answer']}"
        )

    # Export CSV comparison table
    csv_path = RESULTS_DIR / "retrieval_comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow([
            "question_id", "category", "expected_page", "question",
            "small_top1_chunk", "small_top1_page", "small_top1_hybrid", "small_top1_dense", "small_top1_tfidf",
            "small_top3_pages", "small_answer_in_top1", "small_answer_in_top3", "small_mrr",
            "large_top1_chunk", "large_top1_page", "large_top1_hybrid", "large_top1_dense", "large_top1_tfidf",
            "large_top3_pages", "large_answer_in_top1", "large_answer_in_top3", "large_mrr",
        ])
        for sq, lq in zip(small_summary["questions"], large_summary["questions"]):  # type: ignore[arg-type]
            writer.writerow([
                sq["question_id"], sq["category"], sq["expected_page"], sq["question"],
                sq["top1_chunk_id"], sq["top1_page"], sq["top1_combined_score"], sq["top1_dense_score"], sq["top1_tfidf_score"],
                sq["top3_pages"], sq["answer_in_top1"], sq["answer_in_top3"], sq["reciprocal_rank"],
                lq["top1_chunk_id"], lq["top1_page"], lq["top1_combined_score"], lq["top1_dense_score"], lq["top1_tfidf_score"],
                lq["top3_pages"], lq["answer_in_top1"], lq["answer_in_top3"], lq["reciprocal_rank"],
            ])

    # Export full JSON evaluation artifact
    eval_json_path = RESULTS_DIR / "retrieval_evaluation.json"
    eval_payload = {
        "pdf_path": str(DEFAULT_PDF.relative_to(ROOT_DIR)).replace("\\", "/"),
        "pdf_backend": pdf_backend,
        "num_pages": len(pages),
        "total_words": total_words,
        "pages_summary": [asdict(p) for p in pages],
        "small_config": small_summary,
        "large_config": large_summary,
        "selected_for_qa": best_summary["config_label"],
    }
    eval_json_path.write_text(json.dumps(eval_payload, indent=2), encoding="utf-8")

    # Export Mini Project 3 sample Q&A JSON
    qa_json_path = RESULTS_DIR / "sample_qa_results.json"
    qa_payload = {
        "pdf_path": str(DEFAULT_PDF.relative_to(ROOT_DIR)).replace("\\", "/"),
        "config_used": best_summary["config_label"],
        "abstention_message": ABSTENTION_MESSAGE,
        "in_document_answered": in_doc_answered,
        "in_document_total": len(in_doc_qa),
        "ood_abstained": ood_abstained,
        "ood_total": len(ood_qa),
        "in_document_qa": in_doc_qa,
        "out_of_document_qa": ood_qa,
    }
    qa_json_path.write_text(json.dumps(qa_payload, indent=2), encoding="utf-8")

    # Render SVG comparison chart
    svg_path = RESULTS_DIR / "chunk_size_comparison.svg"
    build_comparison_svg(
        small_summary,
        large_summary,
        [float(r["top_combined_score"]) for r in ood_qa],
        svg_path,
    )

    print(f"\nSaved artifacts to {RESULTS_DIR}:")
    print(f"  - {csv_path.name}")
    print(f"  - {eval_json_path.name}")
    print(f"  - {qa_json_path.name}")
    print(f"  - {svg_path.name}")


if __name__ == "__main__":
    main()
