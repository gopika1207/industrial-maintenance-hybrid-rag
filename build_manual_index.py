"""Build separate page-tagged chunks and embeddings for a verified PDF manual."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pymupdf

ROOT = Path(__file__).resolve().parent
MANUALS_DIR = ROOT / "manuals"
INDEX_DIR = ROOT / "data" / "manual_indexes"
MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
MAX_CHUNK_CHARS = 1400
CHUNK_OVERLAP_CHARS = 180


def _split_text(text: str) -> list[str]:
    normalized = " ".join(text.split())
    chunks = []
    start = 0
    while start < len(normalized):
        end = min(start + MAX_CHUNK_CHARS, len(normalized))
        if end < len(normalized):
            boundary = normalized.rfind(" ", start + MAX_CHUNK_CHARS // 2, end)
            if boundary > start:
                end = boundary
        chunk = normalized[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == len(normalized):
            break
        start = max(end - CHUNK_OVERLAP_CHARS, start + 1)
    return chunks


def extract_manual_chunks(pdf_path: Path, index_name: str) -> list[dict[str, object]]:
    chunks = []
    with pymupdf.open(str(pdf_path)) as pdf:
        for page_number, page in enumerate(pdf, start=1):
            for chunk_number, text in enumerate(_split_text(page.get_text("text")), start=1):
                chunks.append(
                    {
                        "chunk_id": f"{index_name}-p{page_number}-c{chunk_number}",
                        "page_number": page_number,
                        "text": text,
                    }
                )
    return chunks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", required=True, type=Path)
    parser.add_argument(
        "--index-name",
        required=True,
        help="Unique filename-safe index name; does not register or verify the manual.",
    )
    args = parser.parse_args()

    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.index_name):
        parser.error("--index-name may contain only letters, digits, underscores, and hyphens.")
    pdf_path = args.pdf.resolve()
    manuals_root = MANUALS_DIR.resolve()
    if manuals_root not in pdf_path.parents or pdf_path.suffix.casefold() != ".pdf":
        parser.error("--pdf must be a PDF stored inside the project's manuals directory.")
    if not pdf_path.is_file():
        parser.error(f"Manual PDF does not exist: {pdf_path}")

    if args.index_name == "abb_en":
        if pdf_path.name != "ABB_Motor_English.pdf":
            parser.error("abb_en is reserved for ABB_Motor_English.pdf")
        chunks_path = ROOT / "data" / "abb_manual_chunks_en.jsonl"
        embeddings_path = ROOT / "data" / "abb_embeddings_en.npy"
    else:
        chunks_path = INDEX_DIR / f"{args.index_name}.jsonl"
        embeddings_path = INDEX_DIR / f"{args.index_name}.npy"
    chunks_path.parent.mkdir(parents=True, exist_ok=True)
    if chunks_path.exists() or embeddings_path.exists():
        parser.error("Index output already exists; choose a new index name to avoid overwriting it.")

    chunks = extract_manual_chunks(pdf_path, args.index_name)
    if not chunks:
        parser.error("No extractable text was found in the PDF; no index was written.")
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        parser.error(
            "Install the sentence-transformers dependency to build manual embeddings."
        )
    vectors = SentenceTransformer(MODEL_ID, device="cpu").encode(
        [str(chunk["text"]) for chunk in chunks],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    if vectors.ndim != 2 or vectors.shape != (len(chunks), 384):
        raise ValueError(
            f"Unexpected embedding shape {vectors.shape}; expected ({len(chunks)}, 384)."
        )

    with chunks_path.open("x", encoding="utf-8") as handle:
        for chunk in chunks:
            handle.write(json.dumps(chunk, ensure_ascii=False) + "\n")
    with embeddings_path.open("xb") as handle:
        np.save(handle, vectors.astype(np.float32), allow_pickle=False)
    print(f"Wrote {len(chunks)} chunks to {chunks_path}")
    print(f"Wrote embeddings to {embeddings_path}")
    print("The manual is not available to fault analysis until its verified registry mappings exist.")


if __name__ == "__main__":
    main()
