"""
Intellecta RAG Backend - Document Processor
Document parsing for PDF, DOCX, CSV, Excel, TXT, MD, JSON with 512-token chunking.
Optimized for energy sector documents with domain-specific preprocessing.

NOTE:
- Chunking behavior is optimized to address two baseline failure modes:
  (1) Oversized chunks when sentence splitting fails (e.g., single long paragraph / Korean / low punctuation)
  (2) Dropping short docs entirely due to MIN_CHUNK_SIZE (0 chunks)
- Optional metrics collection is enabled via env var INTELLECTA_CHUNK_METRICS=1
- Metrics are stored in-memory in self._last_metrics (used by the terminal test script).
"""

import hashlib
import json
import logging
import os
import re
import uuid
import time
import statistics
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import tiktoken

from models import (
    DocumentChunk, ChunkMetadata, DocumentRecord, DocumentStatus,
    SecurityLevel, IngestResponse
)
from security import security_checker

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ===== Configuration =====

CHUNK_SIZE = 512  # tokens
CHUNK_OVERLAP = 50  # tokens
MIN_CHUNK_SIZE = 100  # tokens

UPLOAD_DIR = Path(__file__).parent / "data" / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

# Supported file extensions
SUPPORTED_EXTENSIONS = {
    ".pdf": "pdf",
    ".docx": "docx",
    ".doc": "doc",
    ".csv": "csv",
    ".xlsx": "excel",
    ".xls": "excel",
    ".txt": "text",
    ".md": "markdown",
    ".json": "json",
    ".hwp": "hwp",
}

# Energy domain keywords for classification
ENERGY_DOMAINS = {
    "solar": ["solar", "photovoltaic", "pv", "panel", "irradiance", "inverter"],
    "wind": ["wind", "turbine", "rotor", "nacelle", "offshore", "onshore"],
    "grid": ["grid", "transmission", "distribution", "substation", "transformer", "voltage"],
    "power_plant": ["power plant", "generation", "capacity", "megawatt", "mw", "gw"],
    "nuclear": ["nuclear", "reactor", "uranium", "fission"],
    "hydro": ["hydro", "dam", "reservoir", "hydroelectric"],
    "storage": ["battery", "storage", "lithium", "energy storage"],
    "anomaly": ["anomaly", "detection", "outlier", "abnormal", "fault"],
}

# Initialize tokenizer
try:
    tokenizer = tiktoken.get_encoding("cl100k_base")
except Exception:
    tokenizer = None
    logger.warning("tiktoken not available, using approximate token counting")


class DocumentProcessor:
    """Process documents into chunks for vector storage."""

    def __init__(self):
        self.chunk_size = CHUNK_SIZE
        self.chunk_overlap = CHUNK_OVERLAP
        self.min_chunk_size = MIN_CHUNK_SIZE

        # Holds metrics for last run if enabled
        self._last_metrics: Optional[Dict[str, Any]] = None

    def get_last_metrics(self) -> Optional[Dict[str, Any]]:
        """Get metrics from the most recent process_file() call (if enabled)."""
        return self._last_metrics

    def process_file(
        self,
        file_path: str,
        filename: str,
        security_level: SecurityLevel = SecurityLevel.PUBLIC,
        source: Optional[str] = None
    ) -> Tuple[List[DocumentChunk], str]:
        """
        Process a file and return chunks.

        Args:
            file_path: Path to the file
            filename: Original filename
            security_level: Security classification
            source: Dataset source (opsd, nrel, etc.)

        Returns:
            Tuple of (chunks, doc_id)
        """
        # Enable metrics only when explicitly requested (test script will set this)
        metrics_enabled = os.getenv("INTELLECTA_CHUNK_METRICS", "0") == "1"
        self._last_metrics = None

        t_total0 = time.perf_counter()

        # Generate document ID
        doc_id = self._generate_doc_id(filename)

        # Determine file type
        ext = Path(filename).suffix.lower()
        file_type = SUPPORTED_EXTENSIONS.get(ext)

        if not file_type:
            raise ValueError(f"Unsupported file type: {ext}")

        # Extract text based on file type
        logger.info(f"Processing {filename} as {file_type}")

        # --- Extract timing ---
        t0 = time.perf_counter()
        if file_type == "pdf":
            text = self._extract_pdf(file_path)
        elif file_type == "docx":
            text = self._extract_docx(file_path)
        elif file_type in ["csv", "excel"]:
            text = self._extract_tabular(file_path, file_type)
        elif file_type == "text":
            text = self._extract_text(file_path)
        elif file_type == "markdown":
            text = self._extract_markdown(file_path)
        elif file_type == "json":
            text = self._extract_json(file_path)
        else:
            text = self._extract_text(file_path)
        extract_ms = (time.perf_counter() - t0) * 1000.0

        if not text or not text.strip():
            raise ValueError(f"No text content extracted from {filename}")

        # --- Preprocess timing ---
        t0 = time.perf_counter()
        text = self._preprocess_text(text)
        preprocess_ms = (time.perf_counter() - t0) * 1000.0

        # Detect domain
        domain = self._detect_domain(text)

        # --- Auto-detect security timing ---
        t0 = time.perf_counter()
        if security_level == SecurityLevel.PUBLIC:
            detected = security_checker.auto_detect_security(text)
            if detected.level_value > 0:
                security_level = detected.detected_level
                logger.info(f"Auto-detected security level: {security_level.value}")
        security_ms = (time.perf_counter() - t0) * 1000.0

        # Pre-compute paragraph info for metrics (does not change chunking behavior)
        paragraphs = text.split('\n\n')
        oversized_paragraphs = 0
        for p in paragraphs:
            p = p.strip()
            if not p:
                continue
            if self._count_tokens(p) > self.chunk_size:
                oversized_paragraphs += 1

        # --- Chunking timing ---
        t0 = time.perf_counter()
        chunks = self._chunk_text(
            text=text,
            doc_id=doc_id,
            filename=filename,
            source=source,
            security_level=security_level,
            domain=domain,
            file_type=file_type
        )
        chunking_ms = (time.perf_counter() - t0) * 1000.0

        total_ms = (time.perf_counter() - t_total0) * 1000.0

        logger.info(f"Created {len(chunks)} chunks from {filename}")

        # Store metrics only if enabled (no behavior change for normal runs)
        if metrics_enabled:
            timings_ms = {
                "extract": extract_ms,
                "preprocess": preprocess_ms,
                "security_detect": security_ms,
                "chunking": chunking_ms,
                "total": total_ms,
            }
            self._last_metrics = self._collect_chunking_metrics(
                filename=filename,
                file_type=file_type,
                doc_id=doc_id,
                source=source,
                security_level=security_level,
                domain=domain,
                processed_text=text,
                paragraphs=paragraphs,
                oversized_paragraphs=oversized_paragraphs,
                chunks=chunks,
                timings_ms=timings_ms,
            )

        return chunks, doc_id

    def _generate_doc_id(self, filename: str) -> str:
        """Generate unique document ID."""
        timestamp = datetime.now().isoformat()
        unique_str = f"{filename}_{timestamp}_{uuid.uuid4().hex[:8]}"
        return hashlib.md5(unique_str.encode()).hexdigest()[:16]

    def _extract_pdf(self, file_path: str) -> str:
        """Extract text from PDF using PyMuPDF."""
        try:
            import fitz  # PyMuPDF

            doc = fitz.open(file_path)
            text_parts = []

            for page_num, page in enumerate(doc):
                page_text = page.get_text()
                if page_text.strip():
                    text_parts.append(f"[Page {page_num + 1}]\n{page_text}")

            doc.close()
            return "\n\n".join(text_parts)

        except ImportError:
            logger.error("PyMuPDF not installed. Install with: pip install PyMuPDF")
            raise
        except Exception as e:
            logger.error(f"Error extracting PDF: {e}")
            raise

    def _extract_docx(self, file_path: str) -> str:
        """Extract text from DOCX."""
        try:
            from docx import Document

            doc = Document(file_path)
            text_parts = []

            for para in doc.paragraphs:
                if para.text.strip():
                    text_parts.append(para.text)

            # Extract tables
            for table in doc.tables:
                for row in table.rows:
                    row_text = " | ".join(cell.text.strip() for cell in row.cells)
                    if row_text.strip():
                        text_parts.append(row_text)

            return "\n\n".join(text_parts)

        except ImportError:
            logger.error("python-docx not installed. Install with: pip install python-docx")
            raise
        except Exception as e:
            logger.error(f"Error extracting DOCX: {e}")
            raise

    def _extract_tabular(self, file_path: str, file_type: str) -> str:
        """Extract text from CSV or Excel files."""
        try:
            if file_type == "csv":
                df = pd.read_csv(file_path, nrows=10000)  # Limit rows
            else:
                df = pd.read_excel(file_path, nrows=10000)

            text_parts = []

            # Add column description
            columns = df.columns.tolist()
            text_parts.append(f"Columns: {', '.join(str(c) for c in columns)}")

            # Add data summary
            text_parts.append(f"Total rows: {len(df)}")

            # Convert to text representation
            for idx, row in df.head(500).iterrows():  # Limit to 500 rows for text
                row_text = " | ".join(f"{col}: {val}" for col, val in row.items() if pd.notna(val))
                text_parts.append(row_text)

            # Add statistical summary for numeric columns
            numeric_cols = df.select_dtypes(include=['number']).columns
            if len(numeric_cols) > 0:
                text_parts.append("\nStatistical Summary:")
                for col in numeric_cols:
                    stats = df[col].describe()
                    text_parts.append(f"{col}: mean={stats['mean']:.2f}, min={stats['min']:.2f}, max={stats['max']:.2f}")

            return "\n".join(text_parts)

        except Exception as e:
            logger.error(f"Error extracting tabular data: {e}")
            raise

    def _extract_text(self, file_path: str) -> str:
        """Extract text from plain text file."""
        try:
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                return f.read()
        except Exception as e:
            logger.error(f"Error extracting text: {e}")
            raise

    def _extract_markdown(self, file_path: str) -> str:
        """Extract text from Markdown file."""
        return self._extract_text(file_path)

    def _extract_json(self, file_path: str) -> str:
        """Extract text from JSON file."""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)

            # Convert to readable text
            return self._json_to_text(data)

        except Exception as e:
            logger.error(f"Error extracting JSON: {e}")
            raise

    def _json_to_text(self, data: Any, prefix: str = "") -> str:
        """Convert JSON data to readable text."""
        if isinstance(data, dict):
            parts = []
            for key, value in data.items():
                if isinstance(value, (dict, list)):
                    parts.append(f"{prefix}{key}:")
                    parts.append(self._json_to_text(value, prefix + "  "))
                else:
                    parts.append(f"{prefix}{key}: {value}")
            return "\n".join(parts)
        elif isinstance(data, list):
            parts = []
            for i, item in enumerate(data[:100]):  # Limit to 100 items
                if isinstance(item, (dict, list)):
                    parts.append(f"{prefix}Item {i + 1}:")
                    parts.append(self._json_to_text(item, prefix + "  "))
                else:
                    parts.append(f"{prefix}- {item}")
            return "\n".join(parts)
        else:
            return str(data)

    def _preprocess_text(self, text: str) -> str:
        """
        Preprocess text with energy domain optimization.
        - Normalize units (MW, GW, kW)
        - Standardize date formats
        - Clean up whitespace
        """
        # Normalize power units
        text = re.sub(r'(\d+)\s*MW', r'\1 MW', text, flags=re.IGNORECASE)
        text = re.sub(r'(\d+)\s*GW', r'\1 GW', text, flags=re.IGNORECASE)
        text = re.sub(r'(\d+)\s*kW', r'\1 kW', text, flags=re.IGNORECASE)
        text = re.sub(r'(\d+)\s*MWh', r'\1 MWh', text, flags=re.IGNORECASE)

        # Normalize voltage units
        text = re.sub(r'(\d+)\s*kV', r'\1 kV', text, flags=re.IGNORECASE)
        text = re.sub(r'(\d+)\s*V\b', r'\1 V', text)

        # Normalize frequency
        text = re.sub(r'(\d+)\s*Hz', r'\1 Hz', text, flags=re.IGNORECASE)

        # Clean up whitespace
        text = re.sub(r'\s+', ' ', text)
        text = re.sub(r'\n\s*\n', '\n\n', text)

        return text.strip()

    def _detect_domain(self, text: str) -> Optional[str]:
        """Detect energy domain from text content."""
        text_lower = text.lower()

        domain_scores = {}
        for domain, keywords in ENERGY_DOMAINS.items():
            score = sum(1 for kw in keywords if kw in text_lower)
            if score > 0:
                domain_scores[domain] = score

        if domain_scores:
            return max(domain_scores, key=domain_scores.get)
        return None

    def _count_tokens(self, text: str) -> int:
        """Count tokens in text."""
        if tokenizer:
            return len(tokenizer.encode(text))
        else:
            # Approximate: ~4 characters per token
            return len(text) // 4

    # ===== Metrics helpers (do not change chunking output) =====

    def _percentile(self, values: List[float], p: float) -> float:
        """Simple percentile without numpy. p in [0, 100]."""
        if not values:
            return 0.0
        s = sorted(values)
        if len(s) == 1:
            return float(s[0])
        k = (len(s) - 1) * (p / 100.0)
        f = int(k)
        c = min(f + 1, len(s) - 1)
        if f == c:
            return float(s[f])
        d0 = s[f] * (c - k)
        d1 = s[c] * (k - f)
        return float(d0 + d1)

    def _stats(self, values: List[float]) -> Dict[str, float]:
        """Return compact stats (min/max/mean/median/p90)."""
        if not values:
            return {"min": 0.0, "max": 0.0, "mean": 0.0, "median": 0.0, "p90": 0.0}
        return {
            "min": float(min(values)),
            "max": float(max(values)),
            "mean": float(statistics.mean(values)),
            "median": float(statistics.median(values)),
            "p90": float(self._percentile(values, 90.0)),
        }

    def _compute_overlap_match_tokens(self, a_text: str, b_text: str) -> int:
        """
        Measures how many tokens of the expected overlap actually match between:
        tail(a) and head(b). Returns matched token count in [0, chunk_overlap].
        """
        if not a_text or not b_text:
            return 0

        if tokenizer:
            a_tokens = tokenizer.encode(a_text)
            b_tokens = tokenizer.encode(b_text)
            tail = a_tokens[-self.chunk_overlap:] if len(a_tokens) >= self.chunk_overlap else a_tokens
            head = b_tokens[:len(tail)]
            match = 0
            for x, y in zip(tail, head):
                if x == y:
                    match += 1
                else:
                    break
            return match
        else:
            # Approximate overlap by characters (~4 chars/token)
            approx_chars = self.chunk_overlap * 4
            a_tail = a_text[-approx_chars:] if len(a_text) >= approx_chars else a_text
            b_head = b_text[:len(a_tail)]
            match_chars = 0
            for x, y in zip(a_tail, b_head):
                if x == y:
                    match_chars += 1
                else:
                    break
            return int(match_chars / 4)  # chars -> tokens approx

    def _collect_chunking_metrics(
        self,
        *,
        filename: str,
        file_type: str,
        doc_id: str,
        source: Optional[str],
        security_level: SecurityLevel,
        domain: Optional[str],
        processed_text: str,
        paragraphs: List[str],
        oversized_paragraphs: int,
        chunks: List["DocumentChunk"],
        timings_ms: Dict[str, float],
    ) -> Dict[str, Any]:
        """Top-10 chunking metrics for paper-quality evaluation."""
        doc_tokens = self._count_tokens(processed_text)
        doc_chars = len(processed_text)

        chunk_token_counts = [self._count_tokens(c.text) for c in chunks]
        chunk_char_counts = [len(c.text) for c in chunks]

        min_chunk_violations = sum(1 for t in chunk_token_counts if t < self.min_chunk_size)

        overlap_matches = []
        if len(chunks) >= 2:
            for i in range(len(chunks) - 1):
                overlap_matches.append(self._compute_overlap_match_tokens(chunks[i].text, chunks[i + 1].text))

        metrics = {
            "timestamp": datetime.now().isoformat(),
            "doc_id": doc_id,
            "filename": filename,
            "file_type": file_type,
            "source": source,
            "security_level": getattr(security_level, "value", str(security_level)),
            "domain": domain,
            "chunk_config": {
                "chunk_size_tokens": self.chunk_size,
                "chunk_overlap_tokens": self.chunk_overlap,
                "min_chunk_size_tokens": self.min_chunk_size,
            },
            # --- Top 10 (some grouped) ---
            "doc_total_tokens": int(doc_tokens),
            "doc_total_chars": int(doc_chars),
            "num_paragraphs": int(sum(1 for p in paragraphs if p.strip())),
            "num_oversized_paragraphs": int(oversized_paragraphs),
            "num_chunks": int(len(chunks)),
            "chunk_tokens_stats": self._stats([float(x) for x in chunk_token_counts]),
            "chunk_chars_stats": self._stats([float(x) for x in chunk_char_counts]),
            "min_chunk_violations": int(min_chunk_violations),
            "overlap_match_tokens_stats": self._stats([float(x) for x in overlap_matches]),
            "timings_ms": {k: float(v) for k, v in timings_ms.items()},
        }
        return metrics

    # ===== Chunking (OPTIMIZED) =====

    def _chunk_text(
        self,
        text: str,
        doc_id: str,
        filename: str,
        source: Optional[str],
        security_level: SecurityLevel,
        domain: Optional[str],
        file_type: str
    ) -> List[DocumentChunk]:
        """
        Split text into overlapping chunks.

        Optimizations (based on baseline failures):
        1) Enforce max chunk size even when sentence splitting fails (single long paragraph / low punctuation / Korean).
        2) Never return 0 chunks for small documents: always emit at least one chunk if there is any text.
        """
        chunks: List[DocumentChunk] = []

        paragraphs = text.split('\n\n')

        current_chunk = ""
        current_tokens = 0
        chunk_index = 0

        def _flush_current_chunk(force: bool = False) -> None:
            """
            Append current_chunk as a chunk.
            - If force=True, flush even if below min_chunk_size (used to avoid 0-chunk docs).
            """
            nonlocal current_chunk, current_tokens, chunk_index, chunks
            if not current_chunk.strip():
                current_chunk = ""
                current_tokens = 0
                return

            if force or current_tokens >= self.min_chunk_size or len(chunks) == 0:
                chunks.append(self._create_chunk(
                    text=current_chunk.strip(),
                    doc_id=doc_id,
                    filename=filename,
                    source=source,
                    chunk_index=chunk_index,
                    security_level=security_level,
                    domain=domain,
                    file_type=file_type
                ))
                chunk_index += 1

            current_chunk = ""
            current_tokens = 0

        def _token_window_split(long_text: str) -> None:
            """
            Fallback splitting when sentence splitting fails.
            Enforces chunk_size with chunk_overlap.
            """
            nonlocal chunk_index, chunks

            step = max(1, self.chunk_size - self.chunk_overlap)

            if tokenizer:
                toks = tokenizer.encode(long_text)
                n = len(toks)
                start = 0
                while start < n:
                    end = min(n, start + self.chunk_size)
                    chunk_text = tokenizer.decode(toks[start:end]).strip()
                    if chunk_text:
                        chunks.append(self._create_chunk(
                            text=chunk_text,
                            doc_id=doc_id,
                            filename=filename,
                            source=source,
                            chunk_index=chunk_index,
                            security_level=security_level,
                            domain=domain,
                            file_type=file_type
                        ))
                        chunk_index += 1
                    start += step
            else:
                # Approx chars per token ~= 4
                chunk_chars = self.chunk_size * 4
                overlap_chars = self.chunk_overlap * 4
                step_chars = max(1, chunk_chars - overlap_chars)

                start = 0
                n = len(long_text)
                while start < n:
                    end = min(n, start + chunk_chars)
                    chunk_text = long_text[start:end].strip()
                    if chunk_text:
                        chunks.append(self._create_chunk(
                            text=chunk_text,
                            doc_id=doc_id,
                            filename=filename,
                            source=source,
                            chunk_index=chunk_index,
                            security_level=security_level,
                            domain=domain,
                            file_type=file_type
                        ))
                        chunk_index += 1
                    start += step_chars

        for para in paragraphs:
            para = para.strip()
            if not para:
                continue

            para_tokens = self._count_tokens(para)

            # If single paragraph exceeds chunk size, handle it carefully
            if para_tokens > self.chunk_size:
                # Flush any accumulated chunk first (force if it's the only content so far)
                if current_chunk:
                    _flush_current_chunk(force=(len(chunks) == 0))

                # Attempt sentence split first
                sentences = re.split(r'(?<=[.!?])\s+', para)

                # If sentence splitting fails (e.g., 1 giant "sentence"), use token-window fallback
                if len(sentences) <= 1:
                    _token_window_split(para)
                    continue

                # Otherwise, sentence-based accumulation with overlap
                for sentence in sentences:
                    sentence = sentence.strip()
                    if not sentence:
                        continue

                    sentence_tokens = self._count_tokens(sentence)

                    if current_tokens + sentence_tokens <= self.chunk_size:
                        current_chunk = (current_chunk + " " + sentence).strip()
                        current_tokens += sentence_tokens
                    else:
                        # Flush even if small if it's the first chunk (avoid 0 chunk)
                        _flush_current_chunk(force=(len(chunks) == 0))

                        overlap_text = self._get_overlap(current_chunk)
                        current_chunk = (overlap_text + " " + sentence).strip()
                        current_tokens = self._count_tokens(current_chunk)

                # After finishing sentences of this oversized paragraph, flush what remains
                if current_chunk:
                    _flush_current_chunk(force=(len(chunks) == 0))

                continue

            # Normal paragraph accumulation
            if current_tokens + para_tokens <= self.chunk_size:
                current_chunk = (current_chunk + "\n\n" + para).strip()
                current_tokens += para_tokens
            else:
                # Flush current (force if it's the first/only content)
                _flush_current_chunk(force=(len(chunks) == 0))

                overlap_text = self._get_overlap(current_chunk)
                current_chunk = (overlap_text + "\n\n" + para).strip()
                current_tokens = self._count_tokens(current_chunk)

        # Final flush: force to avoid dropping small docs
        if current_chunk.strip():
            _flush_current_chunk(force=(len(chunks) == 0))

        # Safety: if there was text but somehow no chunks, emit a tiny chunk (should not happen now)
        if not chunks and text.strip():
            chunks.append(self._create_chunk(
                text=text.strip(),
                doc_id=doc_id,
                filename=filename,
                source=source,
                chunk_index=chunk_index,
                security_level=security_level,
                domain=domain,
                file_type=file_type
            ))

        # Update total_chunks in metadata
        total_chunks = len(chunks)
        for chunk in chunks:
            chunk.metadata.total_chunks = total_chunks

        return chunks

    def _get_overlap(self, text: str) -> str:
        """Get overlap text from the end of a chunk."""
        if not text:
            return ""

        if tokenizer:
            tokens = tokenizer.encode(text)
            overlap_tokens = tokens[-self.chunk_overlap:]
            return tokenizer.decode(overlap_tokens)
        else:
            # Approximate overlap by characters
            chars = self.chunk_overlap * 4
            return text[-chars:] if len(text) > chars else text

    def _create_chunk(
        self,
        text: str,
        doc_id: str,
        filename: str,
        source: Optional[str],
        chunk_index: int,
        security_level: SecurityLevel,
        domain: Optional[str],
        file_type: str
    ) -> DocumentChunk:
        """Create a DocumentChunk object."""
        # Generate a proper UUID for Qdrant compatibility
        chunk_id = str(uuid.uuid4())

        metadata = ChunkMetadata(
            doc_id=doc_id,
            filename=filename,
            source=source,
            chunk_index=chunk_index,
            total_chunks=0,  # Updated later
            security_level=security_level,
            created_at=datetime.now(),
            domain=domain,
            file_type=file_type
        )

        return DocumentChunk(
            id=chunk_id,
            text=text,
            metadata=metadata
        )


# ===== Global Processor Instance =====

document_processor = DocumentProcessor()


def get_supported_extensions() -> List[str]:
    """Get list of supported file extensions."""
    return list(SUPPORTED_EXTENSIONS.keys())
