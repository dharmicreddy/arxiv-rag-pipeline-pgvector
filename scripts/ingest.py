"""CLI for running ingestion.

Example:
    python scripts/ingest.py --query "cat:cs.LG" --max 200
    python scripts/ingest.py --query "cat:cs.CL AND ti:retrieval" --max 50
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Allow running as `python scripts/ingest.py` without install
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from arxiv_rag.ingest.pipeline import ingest  # noqa: E402
from arxiv_rag.logging_config import configure_logging  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Ingest arXiv papers into pgvector.")
    parser.add_argument(
        "--query",
        default="cat:cs.LG",
        help='arXiv search query, default "cat:cs.LG"',
    )
    parser.add_argument(
        "--max",
        type=int,
        default=100,
        help="max papers to fetch (default: 100)",
    )
    args = parser.parse_args()

    configure_logging()
    stats = ingest(args.query, args.max)
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
