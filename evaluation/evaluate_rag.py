"""Read-only Industrial Maintenance Copilot evaluation.

Usage (from Streamlit app's project directory):
    ..\\.venv\\Scripts\\python.exe .\\evaluation\\evaluate_rag.py

No API key is required. Manual prompts require independent PDF page labels
before retrieval accuracy metrics are valid. The script never changes app.py.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
from datetime import datetime, timezone
from pathlib import Path

MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
MCP_URL = "http://127.0.0.1:8002/mcp"


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def save_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def filtered_top(ranked_indices: list[int], docs: list[dict], k: int = 5) -> list[dict]:
    output = []
    for idx in ranked_indices:
        doc = docs[idx]
        passage = doc["text"]
        if len(passage) < 180 or "© Copyright" in passage:
            continue
        output.append({
            "chunk_id": doc["chunk_id"],
            "page": int(doc["page_number"]),
            "preview": passage[:220].replace("\n", " "),
        })
        if len(output) == k:
            break
    return output


def retrieval_benchmark(root: Path, cases: list[dict], output: Path) -> dict:
    try:
        import numpy as np
        from rank_bm25 import BM25Okapi
        from sentence_transformers import SentenceTransformer
    except ImportError as ex:
        raise RuntimeError(
            "Missing dependency in Streamlit .venv. Install numpy rank-bm25 sentence-transformers."
        ) from ex

    chunks_path = root / "data" / "abb_manual_chunks_en.jsonl"
    embeddings_path = root / "data" / "abb_embeddings_en.npy"
    for path in (chunks_path, embeddings_path):
        if not path.is_file():
            raise FileNotFoundError(f"Expected Streamlit data file missing: {path}")

    with chunks_path.open(encoding="utf-8") as stream:
        docs = [json.loads(line) for line in stream if line.strip()]
    vectors = np.load(embeddings_path, allow_pickle=False)
    if not docs or vectors.shape != (len(docs), 384):
        raise ValueError(f"Mismatch: docs={len(docs)}, embeddings={vectors.shape}; expected N×384")
    bm25 = BM25Okapi([tokenize(doc["text"]) for doc in docs])
    encoder = SentenceTransformer(MODEL_ID, device="cpu")

    preds = []
    for case in cases:
        if case["type"] != "manual":
            continue
        tokens = tokenize(case["question"])
        if not tokens:
            continue
        lex = bm25.get_scores(tokens)
        lex_ids = [int(i) for i in np.argsort(lex)[::-1] if lex[i] > 0][:20]
        qv = encoder.encode(case["question"], normalize_embeddings=True)
        sem_scores = vectors @ qv
        sem_ids = [int(i) for i in np.argsort(sem_scores)[::-1] if sem_scores[i] >= 0.25][:20]
        rrf = {}
        for ranking in (lex_ids, sem_ids):
            for rank, i in enumerate(ranking, start=1):
                rrf[i] = rrf.get(i, 0.0) + 1.0 / (60 + rank)
        hybrid_ids = sorted(rrf, key=rrf.get, reverse=True)
        pred = {
            "id": case["id"],
            "question": case["question"],
            "gold_pages_verified": case.get("expected_pages", []),
            "bm25": filtered_top(lex_ids, docs),
            "semantic": filtered_top(sem_ids, docs),
            "hybrid": filtered_top(hybrid_ids, docs),
        }
        preds.append(pred)

    save_json(output / "retrieval_predictions.json", preds)
    totals = {}
    labelled = [p for p in preds if p["gold_pages_verified"]]
    for method in ("bm25", "semantic", "hybrid"):
        if not labelled:
            totals[method] = {"labelled_questions": 0, "hit_at_5": None, "mrr_at_5": None, "recall_at_5": None}
            continue
        hits, rr, recall = [], [], []
        for pred in labelled:
            gold = set(int(x) for x in pred["gold_pages_verified"])
            ranked = [int(x["page"]) for x in pred[method]]
            first_hit = next((i for i, page in enumerate(ranked, 1) if page in gold), None)
            hits.append(float(first_hit is not None))
            rr.append(1.0 / first_hit if first_hit else 0.0)
            recall.append(len(gold.intersection(ranked)) / len(gold))
        totals[method] = {
            "labelled_questions": len(labelled),
            "hit_at_5": round(sum(hits) / len(hits), 4),
            "mrr_at_5": round(sum(rr) / len(rr), 4),
            "recall_at_5": round(sum(recall) / len(recall), 4),
        }
    save_json(output / "retrieval_metrics.json", totals)
    return {"manual_questions": len(preds), "verified_gold_labels": len(labelled), "metrics": totals, "predictions": preds}


async def test_inventory_cases(cases: list[dict]) -> list[dict]:
    from fastmcp import Client
    outputs = []
    async with Client(MCP_URL) as client:
        for case in cases:
            if case["type"] != "inventory":
                continue
            result = await client.call_tool("find_spare_parts", {
                "machine_model": case["machine_model"],
                "keyword": case["keyword"],
            })
            payload = result.data
            if not isinstance(payload, dict) or not isinstance(payload.get("parts"), list):
                raise ValueError("MCP inventory response missing 'parts' list")
            parts = payload["parts"]
            actual_ids = {str(p.get("part_id")) for p in parts}
            expected_ids = set(case["expected_part_ids"])
            compatible = all(str(p.get("compatible_model", "")).upper() == case["machine_model"].upper() for p in parts)
            contains_expected = expected_ids.issubset(actual_ids)
            empty_as_expected = (not parts) if case["expected_empty"] else bool(parts)
            keyword_ok = all(case["keyword"].lower() in str(p.get("part_name", "")).lower() for p in parts)
            passed = compatible and contains_expected and empty_as_expected and keyword_ok
            outputs.append({"id": case["id"], "passed": passed, "actual_part_ids": sorted(actual_ids), "expected_part_ids": sorted(expected_ids), "compatible": compatible, "keyword_ok": keyword_ok, "result": payload})
    return outputs


def write_review(output: Path, retrieval: dict, cases: list[dict], inventory: list[dict], inventory_error: str | None) -> None:
    lines = ["# Industrial Maintenance Copilot – Evaluation Review", "",
             "This is a **pilot** with synthetic inventory and a general ABB motor manual.",
             "Retrieved pages are suggestions for review, **not automatically verified gold labels**.",
             "Actual diagnosis correctness, PDF claims and hallucinations require human validation.", "",
             "## Retrieval comparison", ""]
    lines.append(f"Manual questions: {retrieval['manual_questions']}; independently labelled: {retrieval['verified_gold_labels']}.")
    for method, score in retrieval["metrics"].items():
        if score["labelled_questions"]:
            lines.append(f"- {method}: Hit@5={score['hit_at_5']}, MRR@5={score['mrr_at_5']}, Recall@5={score['recall_at_5']} (n={score['labelled_questions']})")
        else:
            lines.append(f"- {method}: **not scored yet** — no PDF-verified `expected_pages`.")
    lines.extend(["", "## Manual questions: check original ABB PDF before labelling", ""])
    for pred in retrieval["predictions"]:
        pages = {method: [x["page"] for x in pred[method]] for method in ("bm25", "semantic", "hybrid")}
        lines.append(f"- **{pred['id']}** {pred['question']}")
        lines.append(f"  - BM25: {pages['bm25']}; Semantic: {pages['semantic']}; Hybrid: {pages['hybrid']}")
        lines.append(f"  - Verified gold pages: {pred['gold_pages_verified'] or 'PENDING independent PDF review'}")
    lines.extend(["", "## Unsupported / safety cases — manually check Streamlit outputs", ""])
    for case in cases:
        if case["type"] == "unsupported":
            lines.append(f"- **{case['id']}** {case['question']}  ")
            lines.append(f"  Expected: {case['expected_behavior']}")
    lines.extend(["", "## Live MCP inventory checks", ""])
    if inventory_error:
        lines.append(f"**Not tested:** {inventory_error}. Confirm FastMCP 8002 and FastAPI 8001 are running; rerun.")
    else:
        for x in inventory:
            lines.append(f"- **{x['id']}** {'PASS' if x['passed'] else 'FAIL'}: {x['actual_part_ids']}")
    lines.extend(["", "## Next manual action", "",
                  "Open `manuals/ABB_Motor_English.pdf`, independently inspect each relevant physical PDF page,",
                  "then edit `evaluation/evaluation_questions.json` and add correct page numbers under `expected_pages`",
                  "for manual questions. If the manual does not support the question, do not invent page labels;",
                  "mark the case as unsupported or revise the test set. Rerun to generate valid metrics."])
    (output / "evaluation_review.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Read-only Hybrid RAG retrieval benchmark + live MCP inventory tests")
    parser.add_argument("--project-root", type=Path, default=None, help="Folder containing data/ and manuals/; defaults to evaluation/ parent")
    parser.add_argument("--skip-mcp", action="store_true", help="Run retrieval only, no HTTP requests")
    args = parser.parse_args()
    eval_dir = Path(__file__).resolve().parent
    root = (args.project_root or eval_dir.parent).resolve()
    cases = json.loads((eval_dir / "evaluation_questions.json").read_text(encoding="utf-8"))
    types_count = {x: sum(1 for c in cases if c["type"] == x) for x in ("manual", "unsupported", "inventory")}
    if len(cases) != 20 or types_count != {"manual": 12, "unsupported": 4, "inventory": 4}:
        raise ValueError(f"Evaluation bank should have 12 manual + 4 unsupported + 4 inventory: got {types_count}")
    output = eval_dir / "results"
    output.mkdir(exist_ok=True)
    print("Running retrieval evaluation against", root)
    retrieval = retrieval_benchmark(root, cases, output)
    print(f"Manual prompts: {retrieval['manual_questions']}, verified gold labels: {retrieval['verified_gold_labels']}")
    for method, scores in retrieval["metrics"].items():
        print(method, scores)
    inventory, inventory_error = [], None
    if not args.skip_mcp:
        try:
            inventory = asyncio.run(test_inventory_cases(cases))
            save_json(output / "inventory_results.json", inventory)
            print("Live MCP inventory:", [(x["id"], "PASS" if x["passed"] else "FAIL") for x in inventory])
        except Exception as ex:
            inventory_error = f"{type(ex).__name__}: {ex}"
            print("Live MCP check unavailable:", inventory_error)
    write_review(output, retrieval, cases, inventory, inventory_error)
    save_json(output / "run_summary.json", {
        "run_at_utc": datetime.now(timezone.utc).isoformat(),
        "test_counts": types_count,
        "retrieval_metrics": retrieval["metrics"],
        "mcp_inventory_passed": sum(1 for x in inventory if x["passed"]) if inventory_error is None and not args.skip_mcp else None,
        "mcp_inventory_tested": len(inventory),
        "mcp_error": inventory_error,
        "note": "Unsupported-answer tests require human review; no LLM citation/claim validity score is computed.",
    })
    print("Saved review:", output / "evaluation_review.md")


if __name__ == "__main__":
    main()
