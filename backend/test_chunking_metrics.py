import argparse
import json
import os
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

# Ensure backend is importable when running from repo root
THIS_DIR = Path(__file__).resolve().parent
BACKEND_DIR = THIS_DIR  # backend/
sys.path.insert(0, str(BACKEND_DIR))

from document_processor import DocumentProcessor  # noqa

DATA_DIR = BACKEND_DIR / "data"
DEFAULT_UPLOADS_DIR = DATA_DIR / "uploads"
DEFAULT_HISTORY_PATH = DATA_DIR / "chunking_metrics_history.jsonl"


def get_git_commit() -> Optional[str]:
    try:
        out = subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL)
        return out.decode("utf-8").strip()
    except Exception:
        return None


def torch_cuda_available() -> bool:
    try:
        import torch  # type: ignore
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def append_jsonl(path: Path, record: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def print_summary(m: Dict[str, Any]) -> None:
    print("\n=== Chunking Metrics Summary ===")
    print(f"timestamp: {m.get('timestamp')}")
    print(f"doc_id: {m.get('doc_id')}")
    print(f"filename: {m.get('filename')} ({m.get('file_type')})")
    print(f"source: {m.get('source')}  domain: {m.get('domain')}  security: {m.get('security_level')}")
    cfg = m.get("chunk_config", {})
    print(
        f"chunk_config: size={cfg.get('chunk_size_tokens')} "
        f"overlap={cfg.get('chunk_overlap_tokens')} min={cfg.get('min_chunk_size_tokens')}"
    )
    print(f"doc_total_tokens: {m.get('doc_total_tokens')}  doc_total_chars: {m.get('doc_total_chars')}")
    print(f"num_paragraphs: {m.get('num_paragraphs')}  num_oversized_paragraphs: {m.get('num_oversized_paragraphs')}")
    print(f"num_chunks: {m.get('num_chunks')}  min_chunk_violations: {m.get('min_chunk_violations')}")

    def fmt_stats(name: str):
        s = m.get(name, {})
        return f"min={s.get('min'):.2f} max={s.get('max'):.2f} mean={s.get('mean'):.2f} median={s.get('median'):.2f} p90={s.get('p90'):.2f}"

    print(f"chunk_tokens_stats: {fmt_stats('chunk_tokens_stats')}")
    print(f"chunk_chars_stats:  {fmt_stats('chunk_chars_stats')}")
    print(f"overlap_match_tokens_stats: {fmt_stats('overlap_match_tokens_stats')}")

    t = m.get("timings_ms", {})
    print("timings_ms:")
    for k in ["extract", "preprocess", "security_detect", "chunking", "total"]:
        if k in t:
            print(f"  {k}: {t[k]:.2f} ms")
    print("===============================\n")


def process_one(dp: DocumentProcessor, file_path: Path, sec, source: Optional[str], label: str, out_path: Path) -> None:
    chunks, doc_id = dp.process_file(
        file_path=str(file_path),
        filename=file_path.name,
        security_level=sec,
        source=source
    )

    metrics = dp.get_last_metrics()
    if not metrics:
        raise SystemExit("Metrics were not produced. Ensure INTELLECTA_CHUNK_METRICS=1 and document_processor.py was updated.")

    metrics["run"] = {
        "label": label,
        "git_commit": get_git_commit(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cuda_available": torch_cuda_available(),
        "chunks_returned": len(chunks),
        "doc_id_returned": doc_id,
        "ran_at": datetime.now().isoformat(),
    }

    append_jsonl(out_path, metrics)
    print_summary(metrics)
    print(f"Saved JSONL record to: {out_path}")


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=False)

    group.add_argument("--file", default=None, help="Path to a single file to process")
    group.add_argument("--dir", default=None, help="Directory to process all files inside (non-recursive)")

    parser.add_argument("--security", default="PUBLIC", help="Security level string (PUBLIC/INTERNAL/CONFIDENTIAL/SECRET/TOP_SECRET). Default: PUBLIC")
    parser.add_argument("--source", default=None, help="Optional dataset source tag (opsd/nrel/etc.)")
    parser.add_argument("--out", default=str(DEFAULT_HISTORY_PATH), help=f"Output JSONL path (default: {DEFAULT_HISTORY_PATH})")
    parser.add_argument("--label", default="baseline", help="Run label for comparison (baseline/optimized/etc.)")

    args = parser.parse_args()

    # Default behavior if neither --file nor --dir is provided:
    if not args.file and not args.dir:
        args.dir = str(DEFAULT_UPLOADS_DIR)

    # Enable metrics capture
    os.environ["INTELLECTA_CHUNK_METRICS"] = "1"

    dp = DocumentProcessor()

    from models import SecurityLevel  # noqa
    sec = getattr(SecurityLevel, args.security.upper(), SecurityLevel.PUBLIC)

    out_path = Path(args.out).resolve()

    if args.file:
        file_path = Path(args.file).resolve()
        if not file_path.exists():
            raise SystemExit(f"File not found: {file_path}")
        process_one(dp, file_path, sec, args.source, args.label, out_path)
        return

    dir_path = Path(args.dir).resolve()
    if not dir_path.exists() or not dir_path.is_dir():
        raise SystemExit(f"Directory not found: {dir_path}")

    files = [p for p in dir_path.iterdir() if p.is_file()]
    if not files:
        raise SystemExit(f"No files found in: {dir_path}")

    for p in sorted(files):
        try:
            process_one(dp, p, sec, args.source, args.label, out_path)
        except Exception as e:
            # Continue processing other files but record the error
            err_rec = {
                "timestamp": datetime.now().isoformat(),
                "filename": p.name,
                "file_path": str(p),
                "error": str(e),
                "run": {"label": args.label, "ran_at": datetime.now().isoformat()},
            }
            append_jsonl(out_path, err_rec)
            print(f"[ERROR] {p.name}: {e}")


if __name__ == "__main__":
    main()
