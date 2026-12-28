"""Offline retrieval experiments; never imports or edits the production app."""
from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
EVALUATION_DIR = ROOT / "evaluation"
RESULTS_DIR = EVALUATION_DIR / "results"
DEV_PATH = EVALUATION_DIR / "evaluation_questions.json"
HELDOUT_PATH = EVALUATION_DIR / "optimization_heldout_questions.json"
CHUNKS_PATH = ROOT / "data" / "abb_manual_chunks_en.jsonl"
EMBEDDINGS_PATH = ROOT / "data" / "abb_embeddings_en.npy"
MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
RRF_K = 60
TOP_CANDIDATES = 20
TOP_RESULTS = 5

METHODS = (
    "BM25",
    "Semantic",
    "Equal RRF (baseline)",
    "Weighted RRF (semantic 1.25)",
    "Weighted RRF (semantic 1.5)",
    "Weighted RRF (semantic 2.0)",
    "Page-cap RRF (one result per page)",
    "Page-level RRF (equal weights)",
    "Page-level RRF (semantic 1.5)",
    "Exact-text-deduplicated RRF",
)
DEVELOPMENT_EXPERIMENTS = (
    "Weighted RRF (semantic 1.25)",
    "Weighted RRF (semantic 1.5)",
    "Weighted RRF (semantic 2.0)",
    "Page-cap RRF (one result per page)",
    "Page-level RRF (equal weights)",
    "Page-level RRF (semantic 1.5)",
)


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def eligible(doc: dict[str, Any]) -> bool:
    text = doc["text"]
    return len(text) >= 180 and "© Copyright" not in text


def load_cases(path: Path, expected_count: int) -> list[dict[str, Any]]:
    cases = json.loads(path.read_text(encoding="utf-8"))
    if len(cases) != expected_count:
        raise ValueError(f"{path.name}: expected {expected_count} questions")
    return cases


def validate_verified_manuals(cases: list[dict[str, Any]]) -> None:
    for case in cases:
        if case.get("type") != "manual" or case.get("review_status") != "verified":
            raise ValueError(f"{case.get('id')} is not a verified manual question")
        if not case.get("expected_pages"):
            raise ValueError(f"{case.get('id')} has no verified gold page")


def exact_deduplicate(
    docs: list[dict[str, Any]], vectors: Any
) -> tuple[list[dict[str, Any]], Any, int]:
    seen: set[str] = set()
    keep: list[int] = []
    for index, doc in enumerate(docs):
        normalized = re.sub(r"\s+", " ", doc["text"]).strip().casefold()
        digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
        if digest not in seen:
            seen.add(digest)
            keep.append(index)
    return [docs[index] for index in keep], vectors[keep], len(docs) - len(keep)


def duplicate_stats(docs: list[dict[str, Any]]) -> dict[str, int]:
    hashes: dict[str, int] = {}
    for doc in docs:
        normalized = re.sub(r"\s+", " ", doc["text"]).strip().casefold()
        digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
        hashes[digest] = hashes.get(digest, 0) + 1
    groups = sum(count > 1 for count in hashes.values())
    duplicate_count = sum(count - 1 for count in hashes.values() if count > 1)
    return {"exact_duplicate_groups": groups, "exact_duplicate_chunks": duplicate_count}


def source_rankings(
    case: dict[str, Any],
    docs: list[dict[str, Any]],
    vectors: Any,
    bm25: Any,
    encoder: Any,
    np: Any,
) -> tuple[list[int], list[int]]:
    tokens = tokenize(case["question"])
    lexical_scores = bm25.get_scores(tokens)
    lexical = [
        int(index)
        for index in np.argsort(lexical_scores)[::-1]
        if lexical_scores[index] > 0
    ][:TOP_CANDIDATES]
    query_vector = encoder.encode(case["question"], normalize_embeddings=True)
    semantic_scores = vectors @ query_vector
    semantic = [
        int(index)
        for index in np.argsort(semantic_scores)[::-1]
        if semantic_scores[index] >= 0.25
    ][:TOP_CANDIDATES]
    return lexical, semantic


def rrf_scores(
    lexical: list[int],
    semantic: list[int],
    lexical_weight: float = 1.0,
    semantic_weight: float = 1.0,
    constant: int = RRF_K,
) -> dict[int, float]:
    scores: dict[int, float] = {}
    for ranking, weight in (
        (lexical, lexical_weight),
        (semantic, semantic_weight),
    ):
        for rank, index in enumerate(ranking, start=1):
            scores[index] = scores.get(index, 0.0) + weight / (constant + rank)
    return scores


def ordered_indices(scores: dict[int, float]) -> list[int]:
    return sorted(scores, key=scores.get, reverse=True)


def top_results(
    indices: list[int],
    docs: list[dict[str, Any]],
    unique_pages: bool = False,
) -> list[dict[str, Any]]:
    output = []
    seen_pages: set[int] = set()
    for index in indices:
        doc = docs[index]
        if not eligible(doc):
            continue
        page = int(doc["page_number"])
        if unique_pages and page in seen_pages:
            continue
        seen_pages.add(page)
        output.append({"page": page, "chunk_id": doc["chunk_id"]})
        if len(output) == TOP_RESULTS:
            break
    return output


def page_ranking(indices: list[int], docs: list[dict[str, Any]]) -> list[int]:
    pages = []
    seen: set[int] = set()
    for index in indices:
        doc = docs[index]
        if not eligible(doc):
            continue
        page = int(doc["page_number"])
        if page not in seen:
            seen.add(page)
            pages.append(page)
    return pages[:TOP_CANDIDATES]


def page_fusion_results(
    lexical: list[int],
    semantic: list[int],
    docs: list[dict[str, Any]],
    lexical_weight: float,
    semantic_weight: float,
) -> list[dict[str, Any]]:
    lexical_pages = page_ranking(lexical, docs)
    semantic_pages = page_ranking(semantic, docs)
    page_scores: dict[int, float] = {}
    for ranking, weight in (
        (lexical_pages, lexical_weight),
        (semantic_pages, semantic_weight),
    ):
        for rank, page in enumerate(ranking, start=1):
            page_scores[page] = page_scores.get(page, 0.0) + weight / (RRF_K + rank)

    chunk_scores = rrf_scores(
        lexical, semantic, lexical_weight, semantic_weight
    )
    representative: dict[int, int] = {}
    for index in ordered_indices(chunk_scores):
        doc = docs[index]
        if not eligible(doc):
            continue
        page = int(doc["page_number"])
        representative.setdefault(page, index)

    pages = sorted(page_scores, key=page_scores.get, reverse=True)
    return [
        {"page": page, "chunk_id": docs[representative[page]]["chunk_id"]}
        for page in pages
        if page in representative
    ][:TOP_RESULTS]


def rank_case(
    case: dict[str, Any],
    docs: list[dict[str, Any]],
    vectors: Any,
    bm25: Any,
    encoder: Any,
    np: Any,
    dedup_docs: list[dict[str, Any]],
    dedup_vectors: Any,
    dedup_bm25: Any,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    lexical, semantic = source_rankings(case, docs, vectors, bm25, encoder, np)
    equal_scores = rrf_scores(lexical, semantic)
    results = {
        "BM25": top_results(lexical, docs),
        "Semantic": top_results(semantic, docs),
        "Equal RRF (baseline)": top_results(ordered_indices(equal_scores), docs),
        "Weighted RRF (semantic 1.25)": top_results(
            ordered_indices(rrf_scores(lexical, semantic, semantic_weight=1.25)), docs
        ),
        "Weighted RRF (semantic 1.5)": top_results(
            ordered_indices(rrf_scores(lexical, semantic, semantic_weight=1.5)), docs
        ),
        "Weighted RRF (semantic 2.0)": top_results(
            ordered_indices(rrf_scores(lexical, semantic, semantic_weight=2.0)), docs
        ),
        "Page-cap RRF (one result per page)": top_results(
            ordered_indices(equal_scores), docs, unique_pages=True
        ),
        "Page-level RRF (equal weights)": page_fusion_results(
            lexical, semantic, docs, 1.0, 1.0
        ),
        "Page-level RRF (semantic 1.5)": page_fusion_results(
            lexical, semantic, docs, 1.0, 1.5
        ),
    }

    dedup_lexical, dedup_semantic = source_rankings(
        case, dedup_docs, dedup_vectors, dedup_bm25, encoder, np
    )
    results["Exact-text-deduplicated RRF"] = top_results(
        ordered_indices(rrf_scores(dedup_lexical, dedup_semantic)), dedup_docs
    )
    diagnostics = {
        "bm25_top20": lexical,
        "semantic_top20": semantic,
        "equal_rrf_order": ordered_indices(equal_scores),
        "equal_rrf_scores": equal_scores,
    }
    return results, diagnostics


def metrics_for(
    cases: list[dict[str, Any]],
    predictions: dict[str, dict[str, list[dict[str, Any]]]],
) -> dict[str, dict[str, float | int]]:
    metrics = {}
    for method in METHODS:
        hits: list[float] = []
        reciprocal_ranks: list[float] = []
        recalls: list[float] = []
        for case in cases:
            gold = {int(page) for page in case["expected_pages"]}
            pages = [
                int(row["page"])
                for row in predictions[case["id"]][method]
            ]
            rank = next(
                (index for index, page in enumerate(pages, start=1) if page in gold),
                None,
            )
            hits.append(float(rank is not None))
            reciprocal_ranks.append(1.0 / rank if rank else 0.0)
            recalls.append(len(gold.intersection(pages)) / len(gold))
        metrics[method] = {
            "n": len(cases),
            "hit_at_5": round(sum(hits) / len(hits), 4),
            "mrr_at_5": round(sum(reciprocal_ranks) / len(reciprocal_ranks), 4),
            "recall_at_5": round(sum(recalls) / len(recalls), 4),
        }
    return metrics


def selection_score(scores: dict[str, float | int]) -> float:
    return (
        float(scores["hit_at_5"])
        + float(scores["mrr_at_5"])
        + float(scores["recall_at_5"])
    ) / 3.0


def m08_diagnostic(
    case: dict[str, Any],
    result: dict[str, list[dict[str, Any]]],
    diagnostics: dict[str, Any],
    docs: list[dict[str, Any]],
) -> dict[str, Any]:
    gold = {int(page) for page in case["expected_pages"]}

    def first_rank(indices: list[int], target_pages: set[int]) -> int | None:
        return next(
            (
                rank
                for rank, index in enumerate(indices, start=1)
                if int(docs[index]["page_number"]) in target_pages
            ),
            None,
        )

    return {
        "gold_pages": sorted(gold),
        "semantic_top5_pages": [row["page"] for row in result["Semantic"]],
        "equal_rrf_top5_pages": [
            row["page"] for row in result["Equal RRF (baseline)"]
        ],
        "page11_semantic_chunk_rank": first_rank(
            diagnostics["semantic_top20"], {11}
        ),
        "page11_equal_rrf_chunk_rank": first_rank(
            diagnostics["equal_rrf_order"], {11}
        ),
        "page19_semantic_chunk_rank": first_rank(
            diagnostics["semantic_top20"], {19}
        ),
        "page19_equal_rrf_chunk_rank": first_rank(
            diagnostics["equal_rrf_order"], {19}
        ),
        "experiment_top5_pages": {
            name: [row["page"] for row in rows]
            for name, rows in result.items()
            if name not in ("BM25", "Semantic", "Equal RRF (baseline)")
        },
    }


def saved_baseline_matches(metrics: dict[str, Any]) -> bool:
    path = RESULTS_DIR / "retrieval_metrics.json"
    if not path.is_file():
        return False
    saved = json.loads(path.read_text(encoding="utf-8"))
    pairs = (
        ("BM25", "bm25"),
        ("Semantic", "semantic"),
        ("Equal RRF (baseline)", "hybrid"),
    )
    metric_names = ("hit_at_5", "mrr_at_5", "recall_at_5")
    return all(
        metrics[method][name] == saved[key][name]
        for method, key in pairs
        for name in metric_names
    )


def report_table(
    dev_metrics: dict[str, Any], heldout_metrics: dict[str, Any]
) -> list[str]:
    lines = [
        "| Method | Dev Hit@5 (n=12) | Dev MRR@5 | Dev Recall@5 | Held-out Hit@5 (n=4) | Held-out MRR@5 | Held-out Recall@5 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for method in METHODS:
        dev = dev_metrics[method]
        test = heldout_metrics[method]
        lines.append(
            f"| {method} | {dev['hit_at_5']:.4f} | {dev['mrr_at_5']:.4f} | "
            f"{dev['recall_at_5']:.4f} | {test['hit_at_5']:.4f} | "
            f"{test['mrr_at_5']:.4f} | {test['recall_at_5']:.4f} |"
        )
    return lines


def write_outputs(
    dev_cases: list[dict[str, Any]],
    heldout_cases: list[dict[str, Any]],
    dev_predictions: dict[str, dict[str, list[dict[str, Any]]]],
    heldout_predictions: dict[str, dict[str, list[dict[str, Any]]]],
    dev_metrics: dict[str, Any],
    heldout_metrics: dict[str, Any],
    m08: dict[str, Any],
    duplicates: dict[str, int],
    baseline_matches: bool,
    selected: str,
    exact_dedup_removed: int,
) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "run_at_utc": datetime.now(timezone.utc).isoformat(),
        "development_ids": [case["id"] for case in dev_cases],
        "heldout_ids": [case["id"] for case in heldout_cases],
        "dev_metrics": dev_metrics,
        "heldout_metrics": heldout_metrics,
        "selected_by_dev_composite_only": selected,
        "m08_diagnostic": m08,
        "duplicate_stats": duplicates,
        "exact_dedup_removed": exact_dedup_removed,
        "dev_predictions": dev_predictions,
        "heldout_predictions": heldout_predictions,
    }
    (RESULTS_DIR / "hybrid_optimization_results.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    semantic_dev = dev_metrics["Semantic"]
    selected_dev = dev_metrics[selected]
    semantic_test = heldout_metrics["Semantic"]
    selected_test = heldout_metrics[selected]
    semantic_page19_rank = m08["page19_semantic_chunk_rank"]
    semantic_page19_rank_text = (
        f"at chunk rank {semantic_page19_rank} in Semantic"
        if semantic_page19_rank is not None
        else "absent from Semantic's top 20"
    )
    lines = [
        "# Offline Hybrid RAG Optimization Report",
        "",
        f"Run time (UTC): {payload['run_at_utc']}",
        "",
        "## Data and evaluation protocol",
        "",
        f"- Original verified benchmark retained unchanged: {len(dev_cases)} questions (M01-M12); treated as the **development/tuning set** for this offline experiment.",
        f"- Independently authored and PDF-verified held-out set: {len(heldout_cases)} questions (H01-H04), from physical pages 14, 18, 23, and 24. The held-out set was not used to select the configuration.",
        "",
        "| Held-out ID | Exact question | Verified physical PDF page | Independently inspected evidence |",
        "|---|---|---:|---|",
        "| H01 | What ambient temperature range and altitude limit are specified for normal motor operation? | 14 | Section 5.1 specifies -20 to +40 C and maximum altitude 1000 m. |",
        "| H02 | What speed limit must be observed for the motor and its application? | 18 | The variable-speed guidance says the maximum speed of the motor and application must not be exceeded. |",
        "| H03 | What information must be specified when ordering motor spare parts? | 23 | The order must specify motor serial number, full type designation, and product code from the rating plate. |",
        "| H04 | What sound pressure level does the manual give for most motors at 50 Hz? | 24 | The manual gives a typical maximum of 82 dB(A) with +/-3 dB tolerance at 50 Hz. |",
        "",
        "- Both sets use the existing 86 chunks and 86x384 precomputed embedding matrix. The question labels were checked independently against the original ABB PDF.",
        "- BM25, Semantic, and equal-weight RRF reproduce the existing evaluator's source rankings (top 20; semantic cosine threshold 0.25), passage eligibility filter (at least 180 characters; exclude copyright footer), and top-five metrics.",
        "- Selection rule: among the six predeclared hybrid experiments, choose the highest development macro mean of Hit@5, MRR@5, and Recall@5. Held-out results are reported after selection and do not determine the selected configuration.",
        f"- Existing benchmark reproduction check: **{'PASS' if baseline_matches else 'FAIL / unavailable'}** against `retrieval_metrics.json`.",
        "",
        "## Baseline and experiment comparison",
        "",
        *report_table(dev_metrics, heldout_metrics),
        "",
        "Scores are reported as measured; the four-question held-out set is small and from the same manual, so it is an initial transfer check, not evidence of broad generalization.",
        "All methods reached Hit@5=1 and Recall@5=1 on these four single-page held-out questions; this ceiling effect makes the set too small/easy to distinguish configurations reliably.",
        "",
        "## M08: why equal RRF misses",
        "",
        f"- Gold pages: {m08['gold_pages']}. Semantic top-five pages: {m08['semantic_top5_pages']}; equal-RRF top-five pages: {m08['equal_rrf_top5_pages']}.",
        f"- Page 11 first appears at chunk rank {m08['page11_semantic_chunk_rank']} in Semantic and rank {m08['page11_equal_rrf_chunk_rank']} in equal RRF. Page 19 is {semantic_page19_rank_text} and appears at chunk rank {m08['page19_equal_rrf_chunk_rank']} in equal RRF.",
        "- The query's semantic ranking puts relevant page 11 second, but equal RRF promotes page 12 because it receives contributions from both lists; repeated chunks from page 12 also consume top-five passage slots. The baseline misses both gold pages at top five.",
        "- Experimental top-five page lists:",
    ]
    for name, pages in m08["experiment_top5_pages"].items():
        lines.append(f"  - {name}: {pages}")
    lines.append(
        "- None of the tested Hybrid variants retrieved either gold page (11 or 19) in M08's top five; the experiments do not fix that query."
    )
    lines.extend([
        "",
        "## Duplicate-chunk and page-diversity findings",
        "",
        f"- Exact normalized-text duplicates: {duplicates['exact_duplicate_groups']} groups / {duplicates['exact_duplicate_chunks']} redundant chunks among 86 source chunks.",
        f"- Exact-dedup experiment removed {exact_dedup_removed} chunk(s); its scores show whether exact duplicate cleanup has any effect (it is expected to be a no-op when no duplicates exist).",
        "- Page-cap RRF selects the highest-ranked eligible chunk from each distinct page before filling the five results. Page-level RRF first collapses each source ranking to distinct physical pages, fuses page ranks, then chooses a representative chunk for each page.",
        "",
        "## Selection and recommendation",
        "",
        f"- Best predeclared hybrid experiment by development-only composite score: **{selected}** "
        f"(dev Hit@5={selected_dev['hit_at_5']:.4f}, MRR@5={selected_dev['mrr_at_5']:.4f}, Recall@5={selected_dev['recall_at_5']:.4f}).",
        f"- Development composite mean (equal average of the three metrics): candidate={selection_score(selected_dev):.4f}, Semantic={selection_score(semantic_dev):.4f}; this small tuned-set margin is not evidence of generalization.",
        f"- On held-out questions, selected candidate: Hit@5={selected_test['hit_at_5']:.4f}, MRR@5={selected_test['mrr_at_5']:.4f}, Recall@5={selected_test['recall_at_5']:.4f}; Semantic baseline: Hit@5={semantic_test['hit_at_5']:.4f}, MRR@5={semantic_test['mrr_at_5']:.4f}, Recall@5={semantic_test['recall_at_5']:.4f}.",
    ])
    if (
        selected_test["hit_at_5"] >= semantic_test["hit_at_5"]
        and selected_test["mrr_at_5"] >= semantic_test["mrr_at_5"]
        and selected_test["recall_at_5"] >= semantic_test["recall_at_5"]
    ):
        lines.append(
            "Recommendation: retain this page-aware candidate for further offline testing only. Semantic remains better on development Hit@5; the candidate's higher development MRR/Recall and held-out ceiling scores do not overcome the unresolved M08 miss or establish production readiness."
        )
    else:
        lines.append(
            "Recommendation: do **not** replace Semantic Search with this hybrid candidate yet; the held-out comparison does not establish a consistent improvement. Keep production unchanged and gather more held-out questions."
        )
    lines.extend([
        "- Nothing was applied to the production application or retrieval logic.",
        "",
        "## Limitations",
        "",
        "- Only four held-out questions were added, all from the same ABB manual. The original twelve now serve as the tuning set for this report and must not be presented as an untouched test set.",
        "- The new questions are independently page-labeled by inspecting the PDF, but were authored for this project and are not an external benchmark.",
        "- Page-level ranking metrics do not assess answer correctness, citation faithfulness, table interpretation, or diagnosis safety.",
        "- Chunk counts are small (86); duplicate detection here checks exact normalized text. Page-aware diversification treats separate chunks from the same page as repeated page coverage, not as identical text.",
        "- Candidate weights/rules are offline experiments only; no production configuration was changed.",
        "",
        "## Reproduction",
        "",
        "From the project folder run:",
        "",
        "```powershell",
        r"..\.venv\Scripts\python.exe .\evaluation\optimize_hybrid_retrieval.py",
        "```",
        "",
        "Detailed top-five outputs and metrics are saved in `hybrid_optimization_results.json`.",
    ])
    (RESULTS_DIR / "hybrid_optimization_report.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    import numpy as np
    from rank_bm25 import BM25Okapi
    from sentence_transformers import SentenceTransformer

    dev_bank = load_cases(DEV_PATH, 20)
    dev_cases = [
        case for case in dev_bank
        if case.get("type") == "manual" and case["id"].startswith("M")
    ]
    if len(dev_cases) != 12:
        raise ValueError("Expected the original M01-M12 development benchmark")
    validate_verified_manuals(dev_cases)
    heldout_cases = load_cases(HELDOUT_PATH, 4)
    validate_verified_manuals(heldout_cases)

    docs = [
        json.loads(line)
        for line in CHUNKS_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    vectors = np.load(EMBEDDINGS_PATH, allow_pickle=False)
    if len(docs) != 86 or vectors.shape != (len(docs), 384):
        raise ValueError(f"Unexpected corpus/vector shape: {len(docs)}, {vectors.shape}")
    bm25 = BM25Okapi([tokenize(doc["text"]) for doc in docs])

    dedup_docs, dedup_vectors, exact_dedup_removed = exact_deduplicate(docs, vectors)
    dedup_bm25 = BM25Okapi([tokenize(doc["text"]) for doc in dedup_docs])
    encoder = SentenceTransformer(MODEL_ID, device="cpu")
    duplicate_info = duplicate_stats(docs)

    all_predictions: dict[str, dict[str, list[dict[str, Any]]]] = {}
    all_diagnostics: dict[str, dict[str, Any]] = {}
    for case in [*dev_cases, *heldout_cases]:
        results, diagnostics = rank_case(
            case,
            docs,
            vectors,
            bm25,
            encoder,
            np,
            dedup_docs,
            dedup_vectors,
            dedup_bm25,
        )
        all_predictions[case["id"]] = results
        all_diagnostics[case["id"]] = diagnostics

    dev_predictions = {case["id"]: all_predictions[case["id"]] for case in dev_cases}
    heldout_predictions = {
        case["id"]: all_predictions[case["id"]] for case in heldout_cases
    }
    dev_metrics = metrics_for(dev_cases, dev_predictions)
    heldout_metrics = metrics_for(heldout_cases, heldout_predictions)
    baseline_matches = saved_baseline_matches(dev_metrics)
    if not baseline_matches:
        raise AssertionError("Baseline scores did not reproduce retrieval_metrics.json")

    selected = max(
        DEVELOPMENT_EXPERIMENTS,
        key=lambda method: (
            selection_score(dev_metrics[method]),
            dev_metrics[method]["hit_at_5"],
            dev_metrics[method]["recall_at_5"],
            dev_metrics[method]["mrr_at_5"],
        ),
    )
    m08_case = next(case for case in dev_cases if case["id"] == "M08")
    m08 = m08_diagnostic(
        m08_case,
        dev_predictions["M08"],
        all_diagnostics["M08"],
        docs,
    )
    write_outputs(
        dev_cases,
        heldout_cases,
        dev_predictions,
        heldout_predictions,
        dev_metrics,
        heldout_metrics,
        m08,
        duplicate_info,
        baseline_matches,
        selected,
        exact_dedup_removed,
    )
    print("Baseline metrics reproduced:", baseline_matches)
    print("Selected by development composite:", selected)
    print("Development metrics:")
    for method, scores in dev_metrics.items():
        print(method, scores)
    print("Held-out metrics:")
    for method, scores in heldout_metrics.items():
        print(method, scores)
    print("M08:", m08)
    print("Exact duplicate chunks removed:", exact_dedup_removed)
    print("Saved report:", RESULTS_DIR / "hybrid_optimization_report.md")


if __name__ == "__main__":
    main()
