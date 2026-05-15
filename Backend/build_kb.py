
import argparse
import json
import os
import sys
import time
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent))

from dotenv import load_dotenv
load_dotenv()


# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="Build LifeLink RAG knowledge base from medical PDFs"
    )
    parser.add_argument(
        "--pdfs",
        default=os.getenv("RAG_RAW_PDFS_DIR", "./data/knowledge_base/raw_pdfs"),
        help="Directory containing medical PDF files  (default: ./data/knowledge_base/raw_pdfs)"
    )
    parser.add_argument(
        "--output",
        default=os.getenv("KNOWLEDGE_BASE_PATH", "./data/knowledge_base"),
        help="Output directory for FAISS index and chunks  (default: ./data/knowledge_base)"
    )
    parser.add_argument(
        "--model",
        default=os.getenv("RAG_EMBED_MODEL", "BAAI/bge-large-en-v1.5"),
        help="HuggingFace embedding model  (default: BAAI/bge-large-en-v1.5)"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="List PDFs and show estimated chunk count; do not build index"
    )
    parser.add_argument(
        "--list-sources",
        action="store_true",
        help="Print the PDF source registry and exit"
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if args.list_sources:
        _print_source_registry()
        return

    pdfs_dir = Path(args.pdfs)
    out_dir  = Path(args.output)

    _print_header(pdfs_dir, out_dir, args.model)

    # ── Validate paths ──────────────────────────────────────────────────────
    if not pdfs_dir.exists():
        _error(
            f"PDF directory not found: {pdfs_dir}\n"
            "  Create it and copy your medical PDFs into it, then re-run."
        )

    pdf_files = sorted(pdfs_dir.glob("*.pdf"))
    if not pdf_files:
        _error(
            f"No PDF files found in {pdfs_dir}\n"
            "  Copy your medical guideline PDFs there and re-run."
        )

    # ── Inventory ───────────────────────────────────────────────────────────
    print(f"Found {len(pdf_files)} PDF(s):\n")
    total_size_mb = 0.0
    for pf in pdf_files:
        size_mb       = pf.stat().st_size / (1024 * 1024)
        total_size_mb += size_mb
        print(f"  {pf.name[:65]:<65s}  {size_mb:>6.1f} MB")

    print(f"\n  Total size: {total_size_mb:.1f} MB")
    print(f"  Estimated chunks (rough): ~{int(total_size_mb * 120)}")
    print(
        "\n  Note: scanned/image-only PDFs will be skipped automatically.\n"
        "        Install OCR (tesseract + pytesseract) for scanned documents."
    )

    if args.dry_run:
        print("\n[DRY RUN] Exiting — remove --dry-run to build the index.\n")
        return

    # ── Check dependencies ─────────────────────────────────────────────────
    print("\nChecking dependencies...")
    _check_deps()

    # ── Build ───────────────────────────────────────────────────────────────
    print("\nExtracting text and building index...\n")
    start = time.time()

    from rag_service import KnowledgeBaseManager
    manager = KnowledgeBaseManager(
        raw_pdfs_dir=str(pdfs_dir),
        index_output_path=str(out_dir),
        embed_model=args.model
    )

    try:
        summary = manager.build()
    except Exception as e:
        print(f"\n  ERROR during build: {e}")
        import traceback; traceback.print_exc()
        sys.exit(1)

    elapsed = time.time() - start

    # ── Write build_info.json ───────────────────────────────────────────────
    build_info = {
        **summary,
        "built_at":        datetime.utcnow().isoformat() + "Z",
        "elapsed_seconds": round(elapsed, 1),
        "model":           args.model,
    }
    # Remove non-serialisable data
    build_info.pop("pdf_summaries", None)

    info_path = out_dir / "build_info.json"
    with open(info_path, "w") as f:
        json.dump(build_info, f, indent=2)

    # ── Print result ────────────────────────────────────────────────────────
    _print_result(summary, elapsed, out_dir)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _print_header(pdfs_dir, out_dir, model):
    print("\n" + "═" * 65)
    print("  LifeLink Knowledge Base Builder")
    print("═" * 65)
    print(f"  PDF source:    {pdfs_dir.resolve()}")
    print(f"  Index output:  {out_dir.resolve()}")
    print(f"  Embed model:   {model}")
    print("═" * 65 + "\n")


def _print_result(summary, elapsed, out_dir):
    print("\n" + "═" * 65)
    print("  Build Complete!")
    print("═" * 65)
    print(f"  PDFs processed:  {summary['pdfs_processed']}")
    if summary.get('pdfs_skipped'):
        print(f"  PDFs skipped:    {summary['pdfs_skipped']}  (no extractable text)")
        for s in summary.get('skipped', []):
            print(f"    ✗ {s}")
    print(f"  Total chunks:    {summary['total_chunks']:,}")
    print(f"  Time elapsed:    {elapsed:.1f}s")

    print(f"\n  Per-PDF summary:")
    for pdf in summary.get('pdf_summaries', []):
        print(
            f"    {pdf['source_id']:<35s}  "
            f"{pdf['pages']:>3} pages  "
            f"{pdf['chunks']:>4} chunks"
        )

    print(f"\n  Index files in {out_dir}:")
    for fname in ["medical.index", "chunks.pkl", "metadata.json", "build_info.json"]:
        p = out_dir / fname
        if p.exists():
            size_kb = p.stat().st_size / 1024
            print(f"    {fname:<25s}  {size_kb:>8.1f} KB")

    print()
    print("  Next: restart the FastAPI server, or call POST /admin/rag/rebuild")
    print("═" * 65 + "\n")


def _check_deps():
    """Verify all required packages are installed."""
    missing  = []
    warnings = []

    checks = [
        ("faiss",              "faiss-cpu",             "FAISS vector index (required)"),
        ("sentence_transformers","sentence-transformers","BGE embedding model (required)"),
        ("rank_bm25",          "rank-bm25",             "BM25 keyword search (required)"),
        ("fitz",               "pymupdf",               "PDF extraction (recommended)"),
        ("pdfplumber",         "pdfplumber",            "PDF extraction fallback"),
    ]

    for module, pkg, desc in checks:
        try:
            __import__(module)
            print(f"  ✓ {pkg:<25s} {desc}")
        except ImportError:
            if pkg in ("faiss-cpu", "sentence-transformers", "rank-bm25"):
                missing.append(pkg)
                print(f"  ✗ {pkg:<25s} MISSING — {desc}")
            else:
                warnings.append(pkg)
                print(f"  ⚠ {pkg:<25s} not installed — {desc}")



    if missing:
        print(f"\n  ERROR: Missing required packages.")
        print(f"  Install with: pip install {' '.join(missing)}")
        sys.exit(1)

    if warnings:
        # Check if at least one PDF extractor is available
        has_fitz = True
        has_pdfplumber = True
        try:
            import fitz
        except ImportError:
            has_fitz = False
        try:
            import pdfplumber
        except ImportError:
            has_pdfplumber = False

        if not has_fitz and not has_pdfplumber:
            print(
                "\n  ERROR: No PDF extractor installed.\n"
                "  Install PyMuPDF (recommended):\n"
                "    pip install pymupdf\n"
                "  Or pdfplumber:\n"
                "    pip install pdfplumber"
            )
            sys.exit(1)

    print()


def _print_source_registry():
    """Print the PDF source registry."""
    from rag_service import PDF_SOURCE_REGISTRY
    print("\nPDF Source Registry:\n")
    for key, meta in PDF_SOURCE_REGISTRY.items():
        print(f"  Key:        {key}")
        print(f"  source_id:  {meta['source_id']}")
        print(f"  title:      {meta['title']}")
        print(f"  authority:  {meta['authority']}")
        print(f"  year:       {meta['year']}")
        print()


def _error(msg: str):
    print(f"\n  ERROR: {msg}\n")
    sys.exit(1)


if __name__ == "__main__":
    main()