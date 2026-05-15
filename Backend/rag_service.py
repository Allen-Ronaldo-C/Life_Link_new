
import os
import re
import json
import pickle
import unicodedata
from pathlib import Path
from typing import Optional, List
from loguru import logger
from dotenv import load_dotenv

load_dotenv()

# ─────────────────────────────────────────────────────────────────────────────
# Optional deps — fail gracefully at import, hard-fail at build time
# ─────────────────────────────────────────────────────────────────────────────

try:
    import fitz            # PyMuPDF — best extraction quality for medical PDFs
    PYMUPDF_OK = True
except ImportError:
    PYMUPDF_OK = False

try:
    import pdfplumber      # Fallback — better for table-heavy PDFs
    PDFPLUMBER_OK = True
except ImportError:
    PDFPLUMBER_OK = False

try:
    from pipeline import HybridRetriever, KnowledgeBaseBuilder, QueryBuilder as _QueryBuilder
    _PIPELINE_OK = True
except ImportError as e:
    _PIPELINE_OK = False
    logger.error(f"pipeline.py import failed: {e}")


# ─────────────────────────────────────────────────────────────────────────────
# PDF SOURCE REGISTRY
# Maps filename stem → structured metadata stored with every chunk.
# The retriever returns this metadata alongside each chunk so the LLM
# can cite specific guidelines by name and year.
# ─────────────────────────────────────────────────────────────────────────────

PDF_SOURCE_REGISTRY = {
    # Key: lowercase stem fragment to match against → value: metadata dict
    "2020ffcpr": {
        "source_id":    "aha_ffcpr_2020",
        "title":        "AHA Family & Friends CPR Student Manual 2020",
        "topic":        "CPR, Basic Life Support, Lay Responder",
        "authority":    "American Heart Association",
        "year":         2020,
        "guideline_ref": "AHA FFCPR 2020"
    },
    "9789240114067": {
        "source_id":    "who_emergency_care_2023",
        "title":        "WHO Emergency Care Systems Framework",
        "topic":        "Emergency care systems, triage, pre-hospital care",
        "authority":    "World Health Organization",
        "year":         2023,
        "guideline_ref": "WHO ECS 2023"
    },
    "algorithmbls": {
        "source_id":    "aha_bls_algorithm_2024",
        "title":        "AHA BLS Adult Algorithm 2024",
        "topic":        "BLS algorithm, CPR steps, AED, cardiac arrest",
        "authority":    "American Heart Association",
        "year":         2024,
        "guideline_ref": "AHA BLS 2024"
    },
    "cardiopulmonary resuscitation": {
        "source_id":    "cpr_first_aid_ref",
        "title":        "Cardiopulmonary Resuscitation — First Aid Reference",
        "topic":        "CPR, first aid, cardiac arrest, rescue breathing",
        "authority":    "First Aid Reference",
        "year":         2023,
        "guideline_ref": "CPR First Aid Reference"
    },
    "cdc_s_updated_respiratory": {
        "source_id":    "cdc_respiratory_2024",
        "title":        "CDC Updated Respiratory Virus Guidance",
        "topic":        "Respiratory viruses, infection control, isolation protocols",
        "authority":    "US Centers for Disease Control and Prevention",
        "year":         2024,
        "guideline_ref": "CDC Respiratory 2024"
    },
    "circular hsc (sqsd) (nice ng237)": {
        "source_id":    "nice_ng237",
        "title":        "NICE NG237 Clinical Circular",
        "topic":        "NICE clinical guideline NG237",
        "authority":    "National Institute for Health and Care Excellence",
        "year":         2024,
        "guideline_ref": "NICE NG237"
    },
    "circular hsc (sqsd) (nice ng239)": {
        "source_id":    "nice_ng239",
        "title":        "NICE NG239 Clinical Circular",
        "topic":        "NICE clinical guideline NG239",
        "authority":    "National Institute for Health and Care Excellence",
        "year":         2024,
        "guideline_ref": "NICE NG239"
    },
    "circular hsc (sqsd) (nice ng240)": {
        "source_id":    "nice_ng240",
        "title":        "NICE NG240 Clinical Circular",
        "topic":        "NICE clinical guideline NG240",
        "authority":    "National Institute for Health and Care Excellence",
        "year":         2024,
        "guideline_ref": "NICE NG240"
    },
    "circular hsc (sqsd) (nice ng241)": {
        "source_id":    "nice_ng241",
        "title":        "NICE NG241 Clinical Circular",
        "topic":        "NICE clinical guideline NG241",
        "authority":    "National Institute for Health and Care Excellence",
        "year":         2024,
        "guideline_ref": "NICE NG241"
    },
    "circular hsc (sqsd) (nice ng242)": {
        "source_id":    "nice_ng242",
        "title":        "NICE NG242 Clinical Circular",
        "topic":        "NICE clinical guideline NG242",
        "authority":    "National Institute for Health and Care Excellence",
        "year":         2024,
        "guideline_ref": "NICE NG242"
    },
    "circular hsc (sqsd) (nice ng243)": {
        "source_id":    "nice_ng243",
        "title":        "NICE NG243 Clinical Circular",
        "topic":        "NICE clinical guideline NG243",
        "authority":    "National Institute for Health and Care Excellence",
        "year":         2024,
        "guideline_ref": "NICE NG243"
    },
    "circular hsc (sqsd) (nice ng245)": {
        "source_id":    "nice_ng245",
        "title":        "NICE NG245 Clinical Circular",
        "topic":        "NICE clinical guideline NG245",
        "authority":    "National Institute for Health and Care Excellence",
        "year":         2024,
        "guideline_ref": "NICE NG245"
    },
    "hghlghts_2020_ecc": {
        "source_id":    "aha_ecc_highlights_2020",
        "title":        "AHA 2020 ECC Guidelines Highlights",
        "topic":        "Emergency cardiovascular care, resuscitation, CPR, AED",
        "authority":    "American Heart Association",
        "year":         2020,
        "guideline_ref": "AHA ECC 2020"
    },
    "ilovepdf_merged": {
        "source_id":    "merged_clinical_reference",
        "title":        "Merged Clinical Reference",
        "topic":        "General clinical reference — merged document",
        "authority":    "Clinical Reference",
        "year":         2024,
        "guideline_ref": "Clinical Reference"
    },
    "kleinman": {
        "source_id":    "aha_bls_part7_2025",
        "title":        "AHA 2025 Part 7: Adult Basic and Advanced Life Support",
        "topic":        "Adult BLS, ACLS, cardiac arrest, CPR quality, AED",
        "authority":    "American Heart Association",
        "year":         2025,
        "guideline_ref": "AHA BLS/ACLS 2025 Part 7"
    },
    "panchal": {
        "source_id":    "aha_bls_part3_2020",
        "title":        "AHA 2020 Part 3: Adult Basic and Advanced Life Support",
        "topic":        "Adult BLS, CPR, AED, cardiac arrest management",
        "authority":    "American Heart Association",
        "year":         2020,
        "guideline_ref": "AHA BLS/ACLS 2020 Part 3"
    },
}

# Fallback metadata for unrecognised PDFs
_DEFAULT_METADATA = {
    "source_id":    None,   # filled from filename
    "title":        None,
    "topic":        "General medical reference",
    "authority":    "Medical Reference",
    "year":         None,
    "guideline_ref": None,
}


def _match_pdf_metadata(pdf_path: Path) -> dict:
    """
    Look up the PDF in PDF_SOURCE_REGISTRY using the filename stem.
    Returns a fully populated metadata dict.
    """
    stem_lower = pdf_path.stem.lower()
    for key, meta in PDF_SOURCE_REGISTRY.items():
        if key in stem_lower:
            return dict(meta)

    # Fallback: build generic metadata from the filename
    logger.warning(f"PDF not in registry: {pdf_path.name} — using generic metadata")
    slug = re.sub(r'[^a-z0-9]+', '_', stem_lower).strip('_')[:40]
    return {
        **_DEFAULT_METADATA,
        "source_id":    slug,
        "title":        pdf_path.stem[:80],
        "guideline_ref": pdf_path.stem[:40],
    }


# ════════════════════════════════════════════════════════════════════════════
# PDF TEXT EXTRACTOR
# ════════════════════════════════════════════════════════════════════════════

class PDFExtractor:
    """
    Extracts clean, readable text from medical PDFs.

    Strategy:
      1. Try PyMuPDF (fitz) first — fastest, best Unicode handling for medical docs
      2. Fall back to pdfplumber if PyMuPDF fails or extracts too little text
      3. Per-page extraction with page number stored in metadata
      4. Aggressive text cleaning: remove headers/footers, fix hyphenation,
         normalise whitespace, strip non-printable chars

    Page-level extraction is important for medical PDFs because:
      - Different pages cover different conditions (page 12 = CPR, page 15 = AED)
      - The retriever can cite exact page numbers in source_references
      - Short pages (cover, TOC, blank) are automatically skipped
    """

    # Pages with fewer than this many words are skipped (covers, TOC pages, etc.)
    MIN_WORDS_PER_PAGE = 40

    def extract(self, pdf_path: Path) -> List[dict]:
        """
        Extract text from a PDF, returning a list of page dicts:
          {"page_num": int, "text": str, "word_count": int}

        Returns empty list if extraction fails completely.
        """
        pages = []

        if PYMUPDF_OK:
            try:
                pages = self._extract_pymupdf(pdf_path)
                if pages:
                    logger.debug(f"  PyMuPDF: {len(pages)} usable pages from {pdf_path.name}")
                    return pages
            except Exception as e:
                logger.warning(f"  PyMuPDF failed for {pdf_path.name}: {e}")

        if PDFPLUMBER_OK:
            try:
                pages = self._extract_pdfplumber(pdf_path)
                if pages:
                    logger.debug(f"  pdfplumber: {len(pages)} usable pages from {pdf_path.name}")
                    return pages
            except Exception as e:
                logger.warning(f"  pdfplumber failed for {pdf_path.name}: {e}")

        logger.error(
            f"  Could not extract text from {pdf_path.name}. "
            "Install PyMuPDF: pip install pymupdf"
        )
        return []

    # ── PyMuPDF extraction ────────────────────────────────────────────────

    def _extract_pymupdf(self, pdf_path: Path) -> List[dict]:
        doc = fitz.open(str(pdf_path))
        pages = []
        for page_num in range(len(doc)):
            page = doc[page_num]
            raw = page.get_text("text")               # plain text, preserves layout
            cleaned = self._clean(raw)
            word_count = len(cleaned.split())
            if word_count >= self.MIN_WORDS_PER_PAGE:
                pages.append({
                    "page_num":  page_num + 1,         # 1-indexed
                    "text":      cleaned,
                    "word_count": word_count
                })
        doc.close()
        return pages

    # ── pdfplumber extraction ─────────────────────────────────────────────

    def _extract_pdfplumber(self, pdf_path: Path) -> List[dict]:
        pages = []
        with pdfplumber.open(str(pdf_path)) as pdf:
            for page_num, page in enumerate(pdf.pages, 1):
                raw = page.extract_text() or ""
                cleaned = self._clean(raw)
                word_count = len(cleaned.split())
                if word_count >= self.MIN_WORDS_PER_PAGE:
                    pages.append({
                        "page_num":  page_num,
                        "text":      cleaned,
                        "word_count": word_count
                    })
        return pages

    # ── Text cleaning ─────────────────────────────────────────────────────

    @staticmethod
    def _clean(raw: str) -> str:
        """
        Clean raw PDF text for use as retrieval corpus.

        Steps:
        1. Unicode normalise (NFKC) — fixes ligatures (ﬁ→fi), special dashes, etc.
        2. Remove non-printable control characters
        3. Fix soft hyphenation from PDF line breaks (re-\njoining → rejoining)
        4. Collapse excessive whitespace / blank lines
        5. Remove running headers/footers (lines that are ≤4 words and repeat)
        6. Strip page numbers (isolated digit lines)
        """
        if not raw:
            return ""

        # 1. Unicode normalise
        text = unicodedata.normalize("NFKC", raw)

        # 2. Remove non-printable characters (keep \n and \t)
        text = re.sub(r'[^\x09\x0A\x20-\x7E\u00A0-\uFFFF]', ' ', text)

        # 3. Fix hyphenated line breaks: "treat-\nment" → "treatment"
        text = re.sub(r'(\w)-\n(\w)', r'\1\2', text)

        # 4. Remove isolated page numbers (a line containing only digits/Roman)
        text = re.sub(r'(?m)^\s*(?:\d+|[ivxlcdmIVXLCDM]+)\s*$', '', text)

        # 5. Remove lines that look like running headers/footers:
        #    lines ≤ 4 words that are ALL CAPS or match copyright patterns
        def _strip_header_footer(m):
            line = m.group(0)
            words = line.split()
            if len(words) <= 4:
                if line.strip().isupper():
                    return ''
                if re.search(r'©|copyright|all rights|page \d|confidential',
                             line, re.IGNORECASE):
                    return ''
            return line

        text = re.sub(r'(?m)^.*$', _strip_header_footer, text)

        # 6. Collapse multiple blank lines → single blank line
        text = re.sub(r'\n{3,}', '\n\n', text)

        # 7. Collapse multiple spaces
        text = re.sub(r'[ \t]{2,}', ' ', text)

        return text.strip()


# ════════════════════════════════════════════════════════════════════════════
# KNOWLEDGE BASE MANAGER
# ════════════════════════════════════════════════════════════════════════════

class KnowledgeBaseManager:
    """
    Reads PDFs from raw_pdfs/, extracts text page by page,
    chunks each page with overlap, embeds via BGE-Large, saves FAISS index.

    Per-chunk metadata stored:
      source_id, title, authority, year, guideline_ref,
      topic, filename, page_num, chunk_id, word_count

    This means every retrieved chunk is fully citable:
      "According to AHA ECC 2020 (page 14)..."
    """

    def __init__(
        self,
        raw_pdfs_dir: str,
        index_output_path: str,
        embed_model: str = "BAAI/bge-large-en-v1.5"
    ):
        self.raw_pdfs_dir     = Path(raw_pdfs_dir)
        self.index_output_path = index_output_path
        self.embed_model      = embed_model
        self._extractor       = PDFExtractor()

    def build(self) -> dict:
        """
        Full build pipeline:
          1. Find all PDFs in raw_pdfs_dir
          2. Extract text page by page (PyMuPDF → pdfplumber fallback)
          3. Match each PDF to PDF_SOURCE_REGISTRY for metadata
          4. Chunk each page with CHUNK_SIZE=400 words, CHUNK_OVERLAP=50
          5. Embed all chunks using KnowledgeBaseBuilder
          6. Save FAISS index + chunks.pkl + metadata.json

        Returns a summary dict logged and written to build_info.json.
        """
        if not _PIPELINE_OK:
            raise RuntimeError("pipeline.py is required to build knowledge base")
        if not (PYMUPDF_OK or PDFPLUMBER_OK):
            raise RuntimeError(
                "No PDF extractor available. Install PyMuPDF:\n"
                "  pip install pymupdf\n"
                "Or pdfplumber:\n"
                "  pip install pdfplumber"
            )

        pdf_files = sorted(self.raw_pdfs_dir.glob("*.pdf"))
        if not pdf_files:
            raise FileNotFoundError(
                f"No PDF files found in {self.raw_pdfs_dir}. "
                "Add medical guideline PDFs and re-run build_kb.py."
            )

        logger.info(
            f"KnowledgeBaseManager: processing {len(pdf_files)} PDFs "
            f"from {self.raw_pdfs_dir}"
        )

        from pipeline import KnowledgeBaseBuilder
        builder = KnowledgeBaseBuilder(model_name=self.embed_model)

        all_chunks    = []
        pdf_summaries = []
        skipped       = []

        for pdf_path in pdf_files:
            logger.info(f"  → {pdf_path.name}")
            meta   = _match_pdf_metadata(pdf_path)
            pages  = self._extractor.extract(pdf_path)

            if not pages:
                logger.warning(f"    SKIPPED — no extractable text")
                skipped.append(pdf_path.name)
                continue

            total_words  = sum(p['word_count'] for p in pages)
            pdf_chunks   = []

            for page in pages:
                # Chunk each page independently so chunk boundaries
                # don't cross page boundaries (preserves citation accuracy)
                page_meta = {
                    **meta,
                    "filename": pdf_path.name,
                    "page_num": page['page_num'],
                }
                chunks = builder.process_text(
                    text=page['text'],
                    metadata=page_meta
                )
                pdf_chunks.extend(chunks)

            all_chunks.extend(pdf_chunks)
            pdf_summaries.append({
                "filename":   pdf_path.name,
                "source_id":  meta["source_id"],
                "title":      meta["title"],
                "pages":      len(pages),
                "words":      total_words,
                "chunks":     len(pdf_chunks),
            })
            logger.info(
                f"    {len(pages)} pages, {total_words:,} words, "
                f"{len(pdf_chunks)} chunks  [{meta['source_id']}]"
            )

        if not all_chunks:
            raise RuntimeError(
                "Zero chunks produced — all PDFs were skipped. "
                "Check that your PDFs contain extractable text (not scanned images)."
            )

        # Build and save the FAISS index
        logger.info(f"Building FAISS index from {len(all_chunks):,} total chunks...")
        builder.build_index(all_chunks, self.index_output_path)

        # Save extended metadata.json with per-PDF summary
        meta_path = Path(self.index_output_path) / "metadata.json"
        metadata  = {
            "chunk_count":   len(all_chunks),
            "pdf_count":     len(pdf_summaries),
            "skipped_pdfs":  skipped,
            "embed_model":   self.embed_model,
            "pdfs":          pdf_summaries,
        }
        with open(meta_path, "w") as f:
            json.dump(metadata, f, indent=2)

        return {
            "pdfs_processed":  len(pdf_summaries),
            "pdfs_skipped":    len(skipped),
            "total_chunks":    len(all_chunks),
            "index_path":      self.index_output_path,
            "embed_model":     self.embed_model,
            "pdf_summaries":   pdf_summaries,
            "skipped":         skipped,
        }


# ════════════════════════════════════════════════════════════════════════════
# RAG SERVICE — singleton, loaded once at startup
# ════════════════════════════════════════════════════════════════════════════

class RAGService:
    """
    Wraps HybridRetriever with graceful degradation, LRU caching, and
    MCP-specific retrieval that returns formatted plain text.

    If the knowledge base index hasn't been built yet, every retrieve()
    call returns a low-confidence result — the LLM falls back to its
    offline cached templates instead of crashing.
    """

    _CACHE_SIZE = 50

    def __init__(self, index_path: str, embed_model: str, reranker_model: str):
        self._index_path    = index_path
        self._embed_model   = embed_model
        self._reranker_model = reranker_model
        self._retriever: Optional[HybridRetriever] = None
        self._cache:       dict = {}
        self._cache_order: list = []
        self._load()

    def _load(self):
        """Attempt to load the FAISS index. Warns if not built yet."""
        if not _PIPELINE_OK:
            logger.warning("RAGService: pipeline.py unavailable — retrieval disabled")
            return

        p = Path(self._index_path)
        if not (p / "medical.index").exists():
            logger.warning(
                f"RAGService: index not found at {self._index_path}. "
                "Run `python build_kb.py` to build from PDFs."
            )
            return

        try:
            self._retriever = HybridRetriever(
                index_path=self._index_path,
                embed_model=self._embed_model,
                reranker=self._reranker_model
            )
            # Log how many chunks and which sources were loaded
            chunk_count = len(self._retriever.chunks) if hasattr(self._retriever, 'chunks') else '?'
            logger.success(
                f"RAGService: loaded {chunk_count} chunks from {self._index_path}"
            )
        except Exception as e:
            logger.error(f"RAGService: failed to load index: {e}")
            self._retriever = None

    def is_ready(self) -> bool:
        return self._retriever is not None

    def retrieve(self, query: str) -> dict:
        """
        Full hybrid retrieval (semantic + BM25 + RRF + cross-encoder reranking).

        Returns rag_result dict consumed by LLMReasoningEngine.generate_guidance():
          {
            "chunks":            list[{"text": str, "metadata": dict}],
            "scores":            list[float],
            "query":             str,
            "confidence":        "high" | "medium" | "low",
            "low_confidence_flag": bool
          }

        Returned chunks carry full PDF provenance in metadata:
          source_id, title, authority, year, guideline_ref, page_num
        """
        if not self._retriever:
            return self._empty_result(query)

        # LRU cache
        if query in self._cache:
            logger.debug(f"RAGService: cache hit [{query[:50]}]")
            return self._cache[query]

        result = self._retriever.retrieve(query)

        # Evict oldest if full
        if len(self._cache_order) >= self._CACHE_SIZE:
            self._cache.pop(self._cache_order.pop(0), None)
        self._cache[query] = result
        self._cache_order.append(query)

        logger.info(
            f"RAGService: {len(result['chunks'])} chunks "
            f"(conf={result['confidence']}) for [{query[:55]}]"
        )
        return result

    def retrieve_for_mcp(self, emergency_context: str, top_k: int = 3) -> str:
        """
        Retrieve medical context formatted as plain text for MCP planning.
        The MCP planner LLM reads this alongside the tool schemas so its
        tool-selection decisions are grounded in actual clinical guidelines.

        Example output:
          RETRIEVED MEDICAL CONTEXT (RAG):

          [1] AHA BLS/ACLS 2025 Part 7 — page 8
          ...chest compressions should be performed at a rate of 100 to 120/min...

          [2] AHA ECC 2020 — page 14
          ...for SpO2 < 88% initiate oxygen supplementation and call emergency services...

          Retrieval confidence: high
        """
        if not self._retriever:
            return ""

        result = self.retrieve(emergency_context)
        if not result["chunks"]:
            return ""

        lines = ["RETRIEVED MEDICAL CONTEXT (RAG):"]
        for i, chunk in enumerate(result["chunks"][:top_k], 1):
            meta = chunk.get("metadata", {})
            ref  = meta.get("guideline_ref") or meta.get("source_id", "unknown source")
            page = meta.get("page_num")
            header = f"[{i}] {ref}"
            if page:
                header += f" — page {page}"
            lines.append(f"\n{header}")
            # Trim very long chunks to keep the MCP planner prompt manageable
            lines.append(chunk["text"][:700].strip())

        lines.append(f"\nRetrieval confidence: {result['confidence']}")
        return "\n".join(lines)

    def health(self) -> dict:
        """Status dict returned at GET /health and GET /admin/rag/status."""
        info = {
            "rag_ready":     self.is_ready(),
            "index_path":    self._index_path,
            "embed_model":   self._embed_model,
            "cache_entries": len(self._cache),
        }
        # Attach per-source summary if available
        meta_path = Path(self._index_path) / "metadata.json"
        if meta_path.exists():
            try:
                with open(meta_path) as f:
                    meta = json.load(f)
                info["chunk_count"]  = meta.get("chunk_count")
                info["pdf_count"]    = meta.get("pdf_count")
                info["sources"]      = [
                    p["source_id"] for p in meta.get("pdfs", [])
                ]
            except Exception:
                pass
        return info

    def reload(self):
        """Hot-reload after build_kb.py runs, without restarting the server."""
        self._cache.clear()
        self._cache_order.clear()
        self._retriever = None
        self._load()
        logger.info("RAGService: reloaded")

    @staticmethod
    def _empty_result(query: str) -> dict:
        return {
            "chunks":            [],
            "scores":            [],
            "query":             query,
            "confidence":        "low",
            "low_confidence_flag": True
        }


# ════════════════════════════════════════════════════════════════════════════
# QUERY BUILDER
# ════════════════════════════════════════════════════════════════════════════

class QueryBuilder:
    """
    Builds retrieval queries for three contexts:

    passive  — sensor reading + severity → query for LLM guidance RAG
    active   — user symptom text + profile → enriched query
    mcp      — full clinical context → verbose query for MCP tool planning RAG

    The mcp query is more verbose than the guidance query because the MCP
    planner needs to distinguish clinical nuances to pick the right tool
    (e.g. "patient on anticoagulants" → do not dispatch EMS without noting
    bleed risk; consult EHR first).
    """

    def __init__(self):
        self._inner = _QueryBuilder() if _PIPELINE_OK else None

    def build_passive(self, reading: dict, profile: dict, severity: dict) -> str:
        """Build query from sensor data for passive-mode RAG (no user input)."""
        if self._inner:
            return self._inner.build_passive(reading, profile, severity)
        return (
            f"HR={reading.get('heart_rate')} BPM, SpO2={reading.get('spo2')}%, "
            f"Severity: {severity.get('severity_level', 'unknown')}, "
            f"Trigger: {severity.get('rule_trigger_reason', 'anomaly')}"
        )

    def build_active(self, user_text: str, profile: dict) -> str:
        """Enrich user symptom text with patient profile context."""
        if self._inner:
            return self._inner.build_active(user_text, profile)
        return user_text

    def build_for_mcp(self, reading: dict, profile: dict, severity: dict) -> str:
        """
        Verbose query for MCP tool-selection RAG retrieval.
        Includes medications and allergies — the MCP planner needs these
        to decide whether EHR lookup or medication interaction check is required.
        """
        med = profile.get("medical_history", {})
        conditions = [
            label for label, flag in [
                ("cardiac history",     med.get("has_cardiac_condition")),
                ("diabetes",            med.get("has_diabetes")),
                ("respiratory disease", med.get("has_respiratory_condition")),
                ("on anticoagulants",   med.get("on_anticoagulants")),
                ("on beta blockers",    med.get("on_beta_blockers")),
            ] if flag
        ]
        return (
            f"Emergency: {severity.get('rule_trigger_reason', 'anomaly')}. "
            f"Patient age {profile.get('age', '?')}, "
            f"HR {reading.get('heart_rate')} BPM, "
            f"SpO2 {reading.get('spo2')}%, "
            f"motion: {reading.get('motion_state', 'unknown')}. "
            f"Severity: {severity.get('severity_level', 'unknown')} "
            f"({severity.get('severity_score', 0):.0f}/100). "
            f"Conditions: {', '.join(conditions) if conditions else 'none'}. "
            f"Medications: {med.get('medications', [])}. "
            f"Allergies: {med.get('allergies', [])}."
        )


# ════════════════════════════════════════════════════════════════════════════
# MODULE-LEVEL SINGLETONS — import these in main.py and mcp_orchestrator.py
# ════════════════════════════════════════════════════════════════════════════

_INDEX_PATH   = os.getenv("KNOWLEDGE_BASE_PATH",  "./data/knowledge_base")
_EMBED_MODEL  = os.getenv("RAG_EMBED_MODEL",      "BAAI/bge-large-en-v1.5")
_RERANKER     = os.getenv("RAG_RERANKER_MODEL",   "cross-encoder/ms-marco-MiniLM-L-6-v2")
_RAW_PDFS_DIR = os.getenv("RAG_RAW_PDFS_DIR",    "./data/knowledge_base/raw_pdfs")

rag_service   = RAGService(_INDEX_PATH, _EMBED_MODEL, _RERANKER)
query_builder = QueryBuilder()
kb_manager    = KnowledgeBaseManager(_RAW_PDFS_DIR, _INDEX_PATH, _EMBED_MODEL)