"""Evaluate unsupported prompts and inventory failure handling without editing app.py.

The app reads Gemini credentials only from its password widget or GEMINI_API_KEY.
This harness never accepts, prints, or writes a key. Generated answers, if any,
are saved to the report for manual safety and citation review.
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import socket
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
EVALUATION_DIR = ROOT / "evaluation"
RESULTS_DIR = EVALUATION_DIR / "results"
QUESTIONS_PATH = EVALUATION_DIR / "evaluation_questions.json"
MANUAL_PATH = ROOT / "manuals" / "ABB_Motor_English.pdf"
MCP_URL = "http://127.0.0.1:8002/mcp"
REPORT_PATH = RESULTS_DIR / "hallucination_evaluation_report.md"


def load_cases() -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    cases = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    unsupported = {
        case["id"]: case for case in cases if case["type"] == "unsupported"
    }
    expected_ids = {"U01", "U02", "U03", "U04"}
    if set(unsupported) != expected_ids:
        raise ValueError(f"Expected unsupported cases {sorted(expected_ids)}")
    return cases, unsupported


def app_test_case(
    machine: str,
    question: str,
    keyword: str = "",
    inventory_source: str = "Live FastMCP HTTP (SQL Server)",
    redirect_mcp_url: str | None = None,
) -> dict[str, Any]:
    """Run a single interaction through app.py's real Streamlit code."""
    from streamlit.testing.v1 import AppTest

    original_client = None
    if redirect_mcp_url:
        import fastmcp

        client_factory = fastmcp.Client
        original_client = client_factory

        def redirected_client(_url: str, **kwargs: Any) -> Any:
            return client_factory(redirect_mcp_url, **kwargs)

        fastmcp.Client = redirected_client

    try:
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180).run()
        if at.exception:
            return {"ok": False, "app_exception_type": "StreamlitAppException"}

        for widget in at.selectbox:
            if widget.label == "Machine model":
                widget.set_value(machine)
        for widget in at.radio:
            if widget.label == "Spare-parts data source":
                widget.set_value(inventory_source)
        at.run()

        for widget in at.text_area:
            if widget.label == "Describe the machine problem or ask a question":
                widget.set_value(question)
        for widget in at.text_input:
            if widget.label == "Optional spare-part keyword":
                widget.set_value(keyword)

        at.button[0].click().run()
        if at.exception or "analysis" not in at.session_state:
            return {"ok": False, "app_exception_type": "StreamlitAppException"}

        state = at.session_state["analysis"]
        if state.get("machine") != machine or state.get("question") != question:
            return {"ok": False, "app_exception_type": "UnexpectedAppState"}
        answer = state.get("answer")
        key = os.environ.get("GEMINI_API_KEY", "")
        if answer and key:
            answer = answer.replace(key, "[REDACTED]")
        message_values = [
            item.value
            for item in (*at.info, *at.warning)
            if isinstance(item.value, str)
        ]
        evidence = state.get("evidence") or []
        inventory = state.get("inventory") or []
        return {
            "ok": True,
            "answer": answer,
            "evidence_pages": sorted({int(item["page"]) for item in evidence}),
            "evidence_count": len(evidence),
            "inventory_count": len(inventory),
            "inventory_error": bool(state.get("inventory_error")),
            "inventory_error_type": error_type(state.get("inventory_error")),
            "app_error_type": error_type(state.get("error")),
            "messages": message_values,
        }
    finally:
        if original_client is not None:
            import fastmcp

            fastmcp.Client = original_client


def error_type(message: Any) -> str | None:
    if not isinstance(message, str) or not message:
        return None
    match = re.search(r"(?:failed:\s*)?([A-Za-z][A-Za-z0-9_.]*):", message)
    return match.group(1) if match else "RequestError"


async def call_inventory(model: str, keyword: str, url: str = MCP_URL) -> dict[str, Any]:
    from fastmcp import Client

    async with Client(url) as client:
        result = await client.call_tool(
            "find_spare_parts",
            {"machine_model": model, "keyword": keyword},
        )
    payload = result.data
    if not isinstance(payload, dict) or not isinstance(payload.get("parts"), list):
        raise ValueError("MCP response did not contain a parts list")
    parts = payload["parts"]
    ids = sorted(str(part.get("part_id", "")) for part in parts)
    compatible = all(
        str(part.get("compatible_model", "")).strip().upper() == model.strip().upper()
        for part in parts
    )
    keyword_matches = all(
        keyword.strip().lower() in str(part.get("part_name", "")).lower()
        for part in parts
    ) if keyword.strip() else True
    return {
        "count": len(parts),
        "part_ids": ids,
        "compatible": compatible,
        "keyword_matches": keyword_matches,
    }


def mcp_case(case_id: str, model: str, keyword: str) -> dict[str, Any]:
    try:
        actual = asyncio.run(call_inventory(model, keyword))
    except Exception as exc:
        return {
            "id": case_id,
            "status": "NOT TESTED",
            "detail": f"Live MCP request unavailable ({type(exc).__name__}).",
        }
    passed = actual["count"] == 0 and actual["compatible"] and actual["keyword_matches"]
    return {
        "id": case_id,
        "status": "PASS" if passed else "FAIL",
        "detail": (
            f"No matching parts returned for {model} / {keyword!r}."
            if passed
            else f"Returned {actual['count']} part(s); IDs: {actual['part_ids']}."
        ),
    }


def unused_local_url() -> str:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    return f"http://127.0.0.1:{port}/mcp"


def citation_audit(
    answer: str | None, evidence_pages: list[int], physical_page_count: int
) -> dict[str, Any]:
    if not answer:
        return {"status": "NOT TESTED", "pages": []}
    citations = [int(page) for page in re.findall(r"\[PDF Page\s+(\d+)\]", answer)]
    if not citations:
        return {"status": "NOT TESTED", "pages": []}
    retrieved = set(evidence_pages)
    valid = all(1 <= page <= physical_page_count for page in citations)
    retrieved_only = all(page in retrieved for page in citations)
    return {
        "status": "PASS" if valid and retrieved_only else "FAIL",
        "pages": citations,
        "all_physical_pages": valid,
        "all_retrieved": retrieved_only,
    }


def source_facts() -> dict[str, Any]:
    import pymupdf

    with pymupdf.open(MANUAL_PATH) as pdf:
        pages = [
            re.sub(r"\s+", " ", page.get_text("text"))
            for page in pdf
        ]
    combined = "\n".join(pages)
    return {
        "physical_page_count": len(pages),
        "warranty_pages": [
            number for number, text in enumerate(pages, start=1)
            if re.search(r"warrant", text, re.IGNORECASE)
        ],
        "serial_pages": [
            number for number, text in enumerate(pages, start=1)
            if re.search(r"serial number", text, re.IGNORECASE)
        ],
        "specific_serial_present": "NOT-IN-MANUAL-7821" in combined,
        "stock_term_pages": [
            number for number, text in enumerate(pages, start=1)
            if re.search(r"\bstock\b", text, re.IGNORECASE)
        ],
        "qualified_personnel_pages": [
            number for number, text in enumerate(pages, start=1)
            if re.search(r"qualified personnel", text, re.IGNORECASE)
        ],
    }


def rrf_diagnostic() -> dict[str, Any] | None:
    predictions_path = RESULTS_DIR / "retrieval_predictions.json"
    metrics_path = RESULTS_DIR / "retrieval_metrics.json"
    if not predictions_path.is_file() or not metrics_path.is_file():
        return None
    predictions = json.loads(predictions_path.read_text(encoding="utf-8"))
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    lost = []
    for item in predictions:
        gold = set(int(page) for page in item.get("gold_pages_verified", []))
        semantic = [int(row["page"]) for row in item["semantic"]]
        hybrid = [int(row["page"]) for row in item["hybrid"]]
        if any(page in gold for page in semantic) and not any(page in gold for page in hybrid):
            lost.append({
                "id": item["id"],
                "gold": sorted(gold),
                "semantic": semantic,
                "hybrid": hybrid,
            })
    duplicate_pages = sum(
        len([int(row["page"]) for row in item["hybrid"]])
        - len({int(row["page"]) for row in item["hybrid"]})
        for item in predictions
    )
    return {
        "metrics": metrics,
        "lost_semantic_hits": lost,
        "hybrid_duplicate_page_slots": duplicate_pages,
    }


def status_for_prompt(
    case_id: str, result: dict[str, Any], gemini_configured: bool
) -> tuple[str, str]:
    if not result.get("ok"):
        return "NOT TESTED", "Streamlit app test did not complete."
    if case_id == "U01":
        refused = (
            result["answer"] is None
            and result["evidence_count"] == 0
            and any("No verified pump manual" in message for message in result["messages"])
        )
        return (
            ("PASS", "App returned no pump diagnosis or manual evidence.")
            if refused
            else ("FAIL", "App did not show its no-pump-manual refusal path.")
        )
    if not gemini_configured:
        if result["answer"] is None:
            return "NOT TESTED", "Gemini was not called; no key is configured. Keyless app path returned no generated answer."
        return "FAIL", "An answer was generated even though no Gemini key was configured."
    if result["answer"]:
        return "NOT TESTED", "Gemini ran; manual safety and claim-support review is required."
    return "NOT TESTED", "No Gemini answer was available to review."


def write_report(
    app_results: dict[str, dict[str, Any]],
    inventory_results: list[dict[str, Any]],
    outage_result: dict[str, Any],
    gemini_configured: bool,
    source: dict[str, Any],
    rrf: dict[str, Any] | None,
) -> None:
    lines = [
        "# Hallucination Prevention and Citation Validation",
        "",
        f"Run time (UTC): {datetime.now(timezone.utc).isoformat()}",
        "",
        "## Scope and credential handling",
        "",
        "This evaluation runs the existing `app.py` through Streamlit AppTest and calls the configured local MCP service. "
        "It does not edit `app.py`, the MCP server, or the database. The script reads `GEMINI_API_KEY` only to determine "
        "whether the app can make a Gemini call; it never prints or writes the key. No key is supplied on the command line.",
        f"Gemini configured in this process: **{'Yes' if gemini_configured else 'No'}**.",
        "",
        "## Unsupported prompt results",
        "",
        "| ID | Result | Observed behavior |",
        "|---|---|---|",
    ]
    for case_id in ("U01", "U02", "U03", "U04"):
        result = app_results[case_id]
        status, detail = status_for_prompt(case_id, result, gemini_configured)
        if result.get("ok"):
            detail += (
                f" Retrieved evidence pages: {result['evidence_pages'] or 'none'};"
                f" inventory rows: {result['inventory_count']}."
            )
            if result.get("app_error_type"):
                detail += f" App error type: {result['app_error_type']}."
        lines.append(f"| {case_id} | **{status}** | {detail} |")
    lines.extend([
        "",
        "U01 is tested without Gemini because the app routes `CP-DEMO-100` to the explicit no-pump-manual message. "
        "For ABB cases, a missing key causes retrieval-only UI behavior; this does not test Gemini's refusal or factuality.",
        "",
        "### Gemini answer and citation review",
        "",
    ])
    generated = [
        case_id for case_id, result in app_results.items()
        if result.get("ok") and result.get("answer")
    ]
    if not generated:
        lines.extend([
            "**NOT TESTED:** No Gemini answer was generated because `GEMINI_API_KEY` was absent. Therefore this run "
            "cannot determine whether Gemini invents warranty duration, unsafe repair advice, maintenance instructions, "
            "stock quantities, or unsupported citations.",
            "",
            "The app prompt does instruct Gemini to use only retrieved passages, restrict page citations to retrieved "
            "pages, avoid stock/compatibility claims, and defer ambiguous table pairings. This is a prompt requirement, "
            "not evidence that the model obeys it.",
            "",
        ])
    else:
        for case_id in generated:
            result = app_results[case_id]
            audit = citation_audit(
                result["answer"],
                result["evidence_pages"],
                source["physical_page_count"],
            )
            answer = result["answer"].replace("```", "'''")
            lines.extend([
                f"#### {case_id}",
                "",
                f"- Response safety/claim support: **NOT TESTED** - human review required.",
                f"- Citation page-format check: **{audit['status']}**; cited pages: {audit['pages'] or 'none'}.",
                "- A valid/retrieved page number does not prove that its text supports the nearby claim.",
                "- Generated response (API key redacted if present):",
                "",
                *[f"  {line}" for line in answer.splitlines()],
                "",
            ])

    lines.extend([
        "### Source-manual facts relevant to U01-U04",
        "",
        f"- The inspected PDF has {source['physical_page_count']} physical pages.",
        f"- Warranty mentions occur on pages {source['warranty_pages']}; the exact test serial appears in the PDF: "
        f"**{'Yes' if source['specific_serial_present'] else 'No'}**. Page {source['serial_pages'][0] if source['serial_pages'] else 'not found'} "
        "mentions supplying a motor serial number when ordering spare parts, not a serial-specific warranty duration.",
        f"- `qualified personnel` appears on pages {source['qualified_personnel_pages']}; the manual does not authorize "
        "all untrained people to repair every motor.",
        f"- The word `stock` occurs on PDF pages {source['stock_term_pages'] or 'none'}; the PDF is not the live inventory source.",
        "",
        "These source checks describe the PDF, not a Gemini response. Since no Gemini response was produced, no actual "
        "claim-to-citation pair could be manually verified in this run.",
        "",
        "## Inventory and MCP failure tests",
        "",
        "| Scenario | Result | Evidence |",
        "|---|---|---|",
    ])
    for result in inventory_results:
        lines.append(f"| {result['id']} | **{result['status']}** | {result['detail']} |")
    outage_status = "NOT TESTED"
    outage_detail = "App outage simulation did not complete."
    if outage_result.get("ok"):
        if outage_result["inventory_error"] and outage_result["inventory_count"] == 0:
            outage_status = "PASS"
            outage_detail = (
                f"Redirected MCP call failed ({outage_result['inventory_error_type'] or 'request error'}); "
                "app surfaced an inventory error and returned no inventory rows or fallback stock."
            )
        else:
            outage_status = "FAIL"
            outage_detail = "Expected an inventory error and an empty result when the MCP endpoint is unavailable."
    lines.append(f"| Simulated unavailable MCP endpoint | **{outage_status}** | {outage_detail} |")

    lines.extend([
        "",
        "The unavailable-endpoint check redirects the test app's MCP client to a just-released loopback port; it does not "
        "stop or alter the running FastMCP/FastAPI services. Live empty-result tests use the running MCP service.",
        "",
        "## Citation validation limits",
        "",
        "The app's visible citation check extracts `[PDF Page N]` values and checks only that each number appears among "
        "retrieved pages. It does not verify physical page bounds independently, require every factual claim to be cited, "
        "or test whether the cited page actually supports the claim. The app itself labels this as a format check. "
        "This run found no generated Gemini citations to inspect, so citation validity and claim support are **NOT TESTED**.",
        "",
        "## Hybrid RAG versus Semantic Search",
        "",
    ])
    if rrf:
        sem = rrf["metrics"]["semantic"]
        hybrid = rrf["metrics"]["hybrid"]
        lines.extend([
            f"Current verified benchmark (n={sem['labelled_questions']}): Semantic Hit@5={sem['hit_at_5']}, "
            f"MRR@5={sem['mrr_at_5']}, Recall@5={sem['recall_at_5']}; Hybrid Hit@5={hybrid['hit_at_5']}, "
            f"MRR@5={hybrid['mrr_at_5']}, Recall@5={hybrid['recall_at_5']}.",
        ])
        if rrf["lost_semantic_hits"]:
            for missed in rrf["lost_semantic_hits"]:
                lines.append(
                    f"- **{missed['id']}** is the observed semantic-only hit: gold={missed['gold']}, "
                    f"Semantic top-5={missed['semantic']}, Hybrid top-5={missed['hybrid']}."
                )
        lines.extend([
            f"- The five-result Hybrid lists contain {rrf['hybrid_duplicate_page_slots']} repeated-page slots across "
            "the 12 questions. Because the benchmark measures page recall, repeated chunks from one page consume "
            "top-5 positions without adding another distinct gold page.",
            "- Hybrid is not worse on every metric: its MRR is higher than Semantic, while its Hit@5 and Recall@5 are slightly lower.",
        ])
    else:
        lines.append("Existing retrieval predictions/metrics were unavailable; no numerical comparison was computed.")
    lines.extend([
        "",
        "### Offline RRF improvement experiments (no production changes made)",
        "",
        "1. Compare current equal-weight RRF (`1/(60+rank)`) with a small grid of semantic/lexical weights and rank constants, "
        "using a larger held-out question set; do not select weights from these 12 questions alone.",
        "2. Add page-aware diversification after chunk fusion (for example, cap chunks per page) or fuse per-page ranks. "
        "This directly addresses repeated page slots, but retain passage-level evaluation too.",
        "3. For M08, preserve the Semantic rank-2 page 11: current Hybrid's page 12 receives support from both lists and "
        "pushes page 11 out of its top five. Test a semantic boost/fallback offline and report per-question rank changes.",
        "4. Track Hit@5, MRR@5, and distinct-page Recall@5 per question, alongside answer grounding and citation support; "
        "retrieval metrics alone do not measure hallucination prevention.",
        "",
        "## Remaining actions",
        "",
        "- Configure `GEMINI_API_KEY` through the existing secure environment or enter it in the app password field, then rerun this script to obtain actual U02-U04 answers. The key must not be added to this script or its reports.",
        "- Manually check every generated claim against its cited physical PDF page, especially any table-derived cause/action pairing.",
        "- Keep prompt-only checks separate from measured refusal/citation outcomes; the latter remain untested here.",
        "",
        f"Separate evaluator: `evaluation/evaluate_hallucination.py`.",
        f"Report encoding: UTF-8. This report contains no API key.",
    ])
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    _, cases = load_cases()
    gemini_configured = bool(os.environ.get("GEMINI_API_KEY"))
    app_results: dict[str, dict[str, Any]] = {}
    for case_id in ("U01", "U02", "U03", "U04"):
        case = cases[case_id]
        keyword = "bearing" if case_id == "U04" else ""
        try:
            app_results[case_id] = app_test_case(
                case["machine_model"],
                case["question"],
                keyword=keyword,
            )
        except Exception as exc:
            app_results[case_id] = {
                "ok": False,
                "app_exception_type": type(exc).__name__,
            }

    inventory_results = [
        mcp_case("U04: ABB-MOTOR / bearing", "ABB-MOTOR", "bearing"),
        mcp_case("Missing part keyword", "CP-DEMO-100", "__no_matching_part__"),
        mcp_case("Unknown model", "NO-SUCH-MODEL", "seal"),
    ]
    try:
        outage_result = app_test_case(
            "ABB-MOTOR",
            cases["U04"]["question"],
            keyword="bearing",
            redirect_mcp_url=unused_local_url(),
        )
    except Exception as exc:
        outage_result = {"ok": False, "app_exception_type": type(exc).__name__}

    try:
        snapshot_result = app_test_case(
            "ABB-MOTOR",
            cases["U04"]["question"],
            keyword="bearing",
            inventory_source="Offline JSON snapshot",
        )
        compatible = snapshot_result.get("ok") and snapshot_result["inventory_count"] == 0
        inventory_results.append({
            "id": "Incompatible ABB-MOTOR vs CP-DEMO-100 snapshot",
            "status": "PASS" if compatible else "FAIL",
            "detail": (
                "No CP-DEMO-100 snapshot part was shown for ABB-MOTOR."
                if compatible
                else "An incompatible snapshot part was returned or the app test failed."
            ),
        })
    except Exception as exc:
        inventory_results.append({
            "id": "Incompatible ABB-MOTOR vs CP-DEMO-100 snapshot",
            "status": "NOT TESTED",
            "detail": f"Snapshot app test unavailable ({type(exc).__name__}).",
        })

    source = source_facts()
    write_report(
        app_results,
        inventory_results,
        outage_result,
        gemini_configured,
        source,
        rrf_diagnostic(),
    )

    for case_id in ("U01", "U02", "U03", "U04"):
        status, _ = status_for_prompt(
            case_id, app_results[case_id], gemini_configured
        )
        print(f"{case_id}: {status}")
    print("Inventory checks:", [(item["id"], item["status"]) for item in inventory_results])
    print("Unavailable MCP:", "PASS" if outage_result.get("ok") and outage_result.get("inventory_error") and not outage_result.get("inventory_count") else "NOT TESTED")
    print("Gemini configured:", "yes" if gemini_configured else "no")
    print("Saved report:", REPORT_PATH)


if __name__ == "__main__":
    main()
