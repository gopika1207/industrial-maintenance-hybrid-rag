"""Local prototype UI for Industrial Maintenance Copilot.

Inputs from the user's Databricks export:
  manuals/ABB_Motor_English.pdf
  data/abb_manual_chunks_en.jsonl
  data/abb_embeddings_en.npy
  data/inventory_snapshot.json

This local demo supports a read-only FastMCP HTTP inventory tool that queries the
  local FastAPI/SQL Server endpoint, direct FastAPI inventory, or an offline snapshot.
"""

from __future__ import annotations
from databricks_source import load_validated_live_errors

import asyncio
import json
import os
import re
import uuid
from urllib import request as urlrequest
from pathlib import Path

import numpy as np
import pymupdf
import streamlit as st
from google import genai
from google.genai import types
from rank_bm25 import BM25Okapi

from maintenance_workflows import (
    ExportValidationError,
    exact_compatible_part,
    load_asset_registry,
    load_error_exports,
    load_manual_registry,
    order_submission_allowed,
    stock_status,
    supported_manual_for_asset,
    supported_replacement_name,
)

ROOT = Path(__file__).resolve().parent
MANUAL_PATH = ROOT / "manuals" / "ABB_Motor_English.pdf"
CHUNKS_PATH = ROOT / "data" / "abb_manual_chunks_en.jsonl"
EMBEDDINGS_PATH = ROOT / "data" / "abb_embeddings_en.npy"
INVENTORY_PATH = ROOT / "data" / "inventory_snapshot.json"
SILVER_ERRORS_PATH = ROOT / "data" / "silver_error_logs.csv"
GOLD_ERRORS_PATH = ROOT / "data" / "gold_top5_errors.csv"
ASSET_REGISTRY_PATH = ROOT / "data" / "machine_asset_registry.csv"
MANUAL_REGISTRY_PATH = ROOT / "data" / "manufacturer_manual_registry.csv"
MANUAL_INDEX_DIR = ROOT / "data" / "manual_indexes"
PARTS_API_URL = "http://127.0.0.1:8001/api/parts"
MCP_HTTP_URL = "http://127.0.0.1:8002/mcp"
MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
GEMINI_MODEL_ID = "gemini-3.5-flash-lite"

st.set_page_config(page_title="Industrial Maintenance Copilot", page_icon="🛠️", layout="wide")


def tokenize(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", s.lower())


@st.cache_resource(show_spinner="Loading manual search model (first run may download weights)…")
def load_search_for_index(chunks_path: str, embeddings_path: str):
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError(
            "Install the sentence-transformers dependency to run semantic manual search."
        ) from exc
    with Path(chunks_path).open("r", encoding="utf-8") as handle:
        docs = [json.loads(line) for line in handle if line.strip()]
    vectors = np.load(embeddings_path, allow_pickle=False)
    if not docs:
        raise ValueError("No manual chunks found.")
    if vectors.shape != (len(docs), 384):
        raise ValueError(
            f"Manual/vector mismatch: {len(docs)} chunks, embeddings {vectors.shape}; "
            "expected (number_of_chunks, 384)."
        )
    keyword = BM25Okapi([tokenize(doc["text"]) for doc in docs])
    encoder = SentenceTransformer(MODEL_ID, device="cpu")
    return docs, vectors, keyword, encoder


def load_search():
    return load_search_for_index(str(CHUNKS_PATH), str(EMBEDDINGS_PATH))


@st.cache_data(show_spinner=False)
def load_inventory() -> list[dict]:
    with INVENTORY_PATH.open("r", encoding="utf-8") as handle:
        result = json.load(handle)
    if not isinstance(result, list):
        raise ValueError("inventory_snapshot.json should contain a list of records.")
    return result


def load_live_inventory() -> list[dict]:
    """Load current spare parts from the user's read-only local SQL Server API."""
    req = urlrequest.Request(
        PARTS_API_URL,
        headers={"Accept": "application/json"},
        method="GET",
    )
    with urlrequest.urlopen(req, timeout=6) as response:
        payload = json.load(response)
    if not isinstance(payload, list) or not all(isinstance(row, dict) for row in payload):
        raise ValueError("/api/parts must return a JSON list of parts")
    return payload



def lookup_live_mcp_inventory(machine_model: str, part_keyword: str) -> list[dict]:
    """Call the real FastMCP HTTP tool (port 8002). Never silently fall back.

    The MCP server itself accesses FastAPI (port 8001) backed by SQL Server.
    """
    # Lazy import preserves the old modes until fastmcp is installed locally.
    from fastmcp import Client as MCPClient

    async def fetch() -> dict:
        async with MCPClient(MCP_HTTP_URL) as client:
            tool_result = await client.call_tool(
                "find_spare_parts",
                {"machine_model": machine_model, "keyword": part_keyword},
            )
            return tool_result.data

    # Streamlit runs its script synchronously, outside an asyncio event loop.
    data = asyncio.run(fetch())
    if not isinstance(data, dict):
        raise ValueError(f"MCP returned an unexpected result: {type(data).__name__}")
    rows = data.get("parts")
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise ValueError("MCP result did not contain a valid 'parts' list")

    # Defense in depth: ensure the MCP tool didn't send another model's part.
    requested = machine_model.strip().upper()
    for row in rows:
        if str(row.get("compatible_model", "")).strip().upper() != requested:
            raise ValueError("MCP returned a part incompatible with the selected machine")
    return [{**row, "stock_status": stock_status(row)} for row in rows]


def create_live_mcp_order(
    request_id: str,
    machine_id: str,
    fault_code: str,
    part_id: str,
    machine_model: str,
    quantity: int,
    confirmed: bool,
) -> dict:
    """Create an explicitly confirmed prototype request through the existing MCP route."""
    if not confirmed:
        raise ValueError("Explicit confirmation is required before creating an order.")
    from fastmcp import Client as MCPClient

    async def create() -> dict:
        async with MCPClient(MCP_HTTP_URL) as client:
            result = await client.call_tool(
                "create_spare_part_order",
                {
                    "request_id": request_id,
                    "machine_id": machine_id,
                    "fault_code": fault_code,
                    "part_id": part_id,
                    "machine_model": machine_model,
                    "quantity": quantity,
                    "confirmed": confirmed,
                },
            )
            return result.data

    payload = asyncio.run(create())
    if not isinstance(payload, dict) or not isinstance(payload.get("order_id"), int):
        raise ValueError("MCP did not return the saved database Order ID.")
    return payload


@st.cache_data(show_spinner=False)
def pdf_page_png(pdf_page: int, manual_path: str = str(MANUAL_PATH)) -> bytes:
    with pymupdf.open(manual_path) as pdf:
        if not (1 <= pdf_page <= len(pdf)):
            raise ValueError("PDF page number outside document.")
        page = pdf[pdf_page - 1]
        return page.get_pixmap(matrix=pymupdf.Matrix(1.6, 1.6)).tobytes("png")


def hybrid_retrieve(query: str, docs, vectors, bm25, model, top_k: int = 5) -> list[dict]:
    query_tokens = tokenize(query)
    if not query_tokens:
        return []

    lexical_scores = bm25.get_scores(query_tokens)
    bm25_ranking = [
        int(i) for i in np.argsort(lexical_scores)[::-1] if lexical_scores[i] > 0
    ][:20]

    query_vector = model.encode(query, normalize_embeddings=True)
    vector_scores = vectors @ query_vector
    semantic_ranking = [
        int(i) for i in np.argsort(vector_scores)[::-1] if vector_scores[i] >= 0.25
    ][:20]

    fused = {}
    for ranking in (bm25_ranking, semantic_ranking):
        for rank, index in enumerate(ranking, start=1):
            fused[index] = fused.get(index, 0.0) + 1.0 / (60 + rank)

    output = []
    for idx in sorted(fused, key=fused.get, reverse=True):
        doc = docs[idx]
        passage = doc["text"]
        page = int(doc["page_number"])
        if len(passage) < 180 or "© Copyright" in passage:
            continue
        output.append(
            {
                "page": page,
                "chunk_id": doc["chunk_id"],
                "text": passage,
                "rrf_score": round(float(fused[idx]), 5),
            }
        )
        if len(output) == top_k:
            break
    return output


def lookup_inventory(model: str, part_keyword: str, rows: list[dict]) -> list[dict]:
    model = model.strip().upper()
    keyword = part_keyword.strip().lower()
    found = []
    for part in rows:
        if str(part.get("compatible_model", "")).strip().upper() != model:
            continue
        if keyword and keyword not in str(part.get("part_name", "")).lower():
            continue
        found.append({**part, "stock_status": stock_status(part)})
    return found


def generate_grounded_answer(query: str, evidence: list[dict], gemini_key: str) -> str:
    context = "\n\n".join(
        f"[PDF Page {r['page']} | Chunk {r['chunk_id']}]\n{r['text']}"
        for r in evidence
    )
    allowed_pages = sorted(set(r["page"] for r in evidence))
    prompt = f"""You are an industrial maintenance research prototype.
Use ONLY the extracted ABB low-voltage motor manual passages provided.
The user is asking about a general ABB motor; exact model applicability has NOT been confirmed.

Requirements:
- Give possible causes, not a confirmed fault diagnosis.
- Give only checks clearly supported by the passages.
- Cite each supported point as [PDF Page N]. Allowed PDF pages: {allowed_pages}.
- Never claim part compatibility or live stock availability.
- PDF tables can have disrupted rows and columns. If a cause/action pairing is unclear,
  say it requires checking the original PDF table instead of guessing.
- If no sufficient evidence, explicitly say so.
- Emphasize trained personnel, isolation of electrical power and equipment safety.
- Keep answer reasonably short with sections: Possible Causes, Recommended Checks,
  Manual References, Safety Notes.

USER QUESTION:\n{query}\n\nMANUAL PASSAGES:\n{context}
"""
    client = genai.Client(api_key=gemini_key)
    response = client.models.generate_content(
        model=GEMINI_MODEL_ID,
        contents=prompt,
        config=types.GenerateContentConfig(temperature=0.1, max_output_tokens=1300),
    )
    return response.text or "No text was returned by Gemini."


def generate_fault_answer(
    query: str,
    evidence: list[dict],
    gemini_key: str,
    structured_logs: list[dict[str, str]],
    document_applicability: str,
) -> str:
    context = "\n\n".join(
        f"[PDF Page {row['page']} | Chunk {row['chunk_id']}]\n{row['text']}"
        for row in evidence
    )
    log_context = "\n".join(
        f"machine_id={row['machine_id']}; fault_code={row['fault_code']}; "
        f"symptom={row['symptom']}; reported_date={row['reported_date']}"
        for row in structured_logs
    )
    allowed_pages = sorted({row["page"] for row in evidence})
    prompt = f"""You are an industrial maintenance assistant. Use ONLY the manufacturer manual passages below.
Treat the Databricks machine-error log as a separate structured observation, not as manual evidence.
The fault code and reported symptom are observations, not a confirmed root cause.

Requirements:
- Never claim a confirmed root cause from a fault code alone.
- Give only checks and remedial steps directly supported by these passages.
- Cite each maintenance claim as [PDF Page N]. Allowed pages: {allowed_pages}.
- The verified document applicability statement is: {document_applicability}
- Do not extend the stated document applicability to other models or equipment.
- Require trained personnel and applicable isolation/safety procedures.
- End with exactly one line in this format:
  REPLACEMENT PART: <the exact manual part name, only if a passage explicitly directs its replacement; otherwise NOT ESTABLISHED>
- Do not infer spare-part compatibility or stock from the manual.

USER QUESTION:\n{query}

HISTORICAL DATABRICKS SILVER ERROR LOGS (separate observational evidence, not PDF evidence):\n{log_context}

MANUFACTURER MANUAL PASSAGES:\n{context}
"""
    client = genai.Client(api_key=gemini_key)
    response = client.models.generate_content(
        model=GEMINI_MODEL_ID,
        contents=prompt,
        config=types.GenerateContentConfig(temperature=0.1, max_output_tokens=1300),
    )
    return response.text or "No text was returned by Gemini."


st.title("🛠️ Industrial Maintenance Copilot")
st.caption("Hybrid RAG (BM25 + semantic search + RRF) · Gemini · ABB manual page viewer · live MCP / SQL Server inventory")
st.info(
    "Prototype only. The ABB manual is general guidance, not model-specific authorization. "
    "All electrical and mechanical inspections must follow manufacturer procedures and workplace safety rules."
)

missing = [str(p.relative_to(ROOT)) for p in (MANUAL_PATH, CHUNKS_PATH, EMBEDDINGS_PATH, INVENTORY_PATH) if not p.is_file()]
if missing:
    st.error("Missing required files in this project folder: " + ", ".join(missing))
    st.code(
        "industrial-maintenance-streamlit/\n"
        "├── app.py\n"
        "├── manuals/ABB_Motor_English.pdf\n"
        "└── data/\n"
        "    ├── abb_manual_chunks_en.jsonl\n"
        "    ├── abb_embeddings_en.npy\n"
        "    └── inventory_snapshot.json",
        language="text",
    )
    st.stop()

with st.sidebar:
    st.subheader("Settings")
    key = st.text_input(
        "Gemini API key (optional until generating answers)",
        value="",
        type="password",
        help="For a local demo. Never commit this key or share screenshots containing it.",
    )
    if not key:
        key = os.environ.get("GEMINI_API_KEY", "")
    st.caption("The Databricks secret is stored in Databricks and is not automatically available on your Windows laptop.")
    st.divider()
    inventory_source = st.radio(
        "Spare-parts data source",
        options=[
            "Live FastMCP HTTP (SQL Server)",
            "Live SQL Server (FastAPI)",
            "Offline JSON snapshot",
        ],
        index=0,
        help="MCP calls http://127.0.0.1:8002/mcp, which queries the live FastAPI "
             "inventory at port 8001. FastAPI mode skips MCP. Offline mode uses the JSON snapshot.",
    )
    st.caption("MCP uses FastMCP HTTP → FastAPI → SQL Server. Keep both backend servers running.")

left, right = st.columns([2, 1])
with left:
    machine = st.selectbox(
        "Machine model",
        options=["ABB-MOTOR", "CP-DEMO-100"],
        help="ABB-MOTOR is a demo label for the general ABB manual, not a verified exact model number.",
    )
    question = st.text_area(
        "Describe the machine problem or ask a question",
        value=(
            "Why is my industrial electric motor overheating?"
            if machine == "ABB-MOTOR"
            else "Is a mechanical seal available for this pump?"
        ),
        height=100,
    )
with right:
    part_keyword = st.text_input("Optional spare-part keyword", value="", placeholder="e.g. seal or bearing")
    st.caption("For pump demo, enter `seal`; for ABB motor, leave blank or search `bearing`.")
    run = st.button("Analyze", type="primary", use_container_width=True)

if run:
    if not question.strip():
        st.warning("Please enter a machine question.")
    else:
        with st.spinner("Checking inventory and searching available manual evidence…"):
            inventory_error = None
            try:
                if inventory_source == "Live FastMCP HTTP (SQL Server)":
                    inventory = lookup_live_mcp_inventory(machine, part_keyword)
                else:
                    rows = (
                        load_live_inventory()
                        if inventory_source == "Live SQL Server (FastAPI)"
                        else load_inventory()
                    )
                    inventory = lookup_inventory(machine, part_keyword, rows)
            except Exception as ex:
                inventory = []
                inventory_error = f"Inventory request failed: {type(ex).__name__}: {ex}"
            found = []
            response_text = None
            error = None
            if machine == "ABB-MOTOR":
                try:
                    docs, vectors, bm25, encoder = load_search()
                    found = hybrid_retrieve(question, docs, vectors, bm25, encoder)
                except Exception as ex:
                    error = f"Manual search failed: {type(ex).__name__}: {ex}"
                if found and key and not error:
                    try:
                        response_text = generate_grounded_answer(question, found, key)
                    except Exception as ex:
                        error = f"Gemini request failed: {type(ex).__name__}: {ex}"
            st.session_state["analysis"] = {
                "machine": machine,
                "question": question,
                "inventory": inventory,
                "inventory_source": inventory_source,
                "inventory_error": inventory_error,
                "evidence": found,
                "answer": response_text,
                "error": error,
            }

if "analysis" in st.session_state:
    result = st.session_state["analysis"]
    st.divider()
    st.subheader("Result")
    st.write("**Machine model:**", result["machine"])

    if result["error"]:
        st.error(result["error"])

    if result["machine"] == "ABB-MOTOR":
        if result["answer"]:
            st.markdown(result["answer"])
            cited_pages = {int(x) for x in re.findall(r"\[PDF Page\s+(\d+)\]", result["answer"])}
            retrieved_pages = {x["page"] for x in result["evidence"]}
            if cited_pages and cited_pages <= retrieved_pages:
                st.success("Citation-format check: cited page numbers were retrieved. This does NOT verify each maintenance claim or table row.")
            else:
                st.warning("Citation check incomplete: some references are absent or do not match retrieved pages.")
        elif result["evidence"] and not result["error"]:
            st.info("Manual evidence retrieved. Enter your Gemini API key in the sidebar and click Analyze for an AI-written answer.")
        elif not result["error"]:
            st.warning("No sufficiently relevant manual passages retrieved for this question.")
        st.warning("This is a general ABB motor manual; check whether it applies to the actual installed motor before acting.")
    else:
        st.info("No verified pump manual is included, so this demo does not generate pump fault diagnosis. Inventory lookup is shown below.")

    st.subheader(f"Spare parts ({result.get('inventory_source', 'Offline JSON snapshot')})")
    if result.get("inventory_error"):
        st.error(result["inventory_error"])
        st.info("For MCP mode, keep FastMCP on port 8002 AND FastAPI on port 8001 running. You can also select the direct FastAPI or offline mode.")
    elif result["inventory"]:
        columns = ["part_id", "part_name", "compatible_model", "stock_qty", "stock_status", "warehouse", "rack"]
        st.dataframe(
            [{column: part.get(column) for column in columns} for part in result["inventory"]],
            hide_index=True,
            use_container_width=True,
        )
    else:
        st.info("No verified compatible parts were found in the selected inventory source. This does not prove none exist elsewhere.")

    if result["evidence"]:
        st.subheader("Manual evidence and original PDF page viewer")
        st.caption("RRF scores rank retrieved passages; they are not diagnosis confidence scores. Verify troubleshooting tables against the original page image.")
        for passage in result["evidence"]:
            with st.expander(f"PDF page {passage['page']} · {passage['chunk_id']} · RRF {passage['rrf_score']}"):
                st.write(passage["text"])
        available_pages = sorted({r["page"] for r in result["evidence"]})
        selected_page = st.selectbox("Open original PDF page", options=available_pages)
        st.image(pdf_page_png(selected_page), caption=f"ABB manual, physical PDF page {selected_page}")

    report = {
        k: v for k, v in result.items() if k not in ("error", "inventory_error")
    }
    st.download_button(
        "Download demo result as JSON",
        data=json.dumps(report, indent=2, ensure_ascii=False),
        file_name="maintenance_copilot_result.json",
        mime="application/json",
    )

st.divider()
st.header("Databricks machine-error workflow")
error_data_source = st.radio(
    "Select machine error data source",
    ["Live Databricks SQL", "Local CSV snapshot"],
    index=0,
    key="error_data_source",
)
if error_data_source == "Live Databricks SQL":
    st.caption(
        "Live Silver and Gold data retrieved from Databricks SQL."
    )
else:
    st.caption(
        "Offline mode: local CSV snapshots, including synthetic demo records."
    )
st.caption(
    "Fault-to-manual matching requires a verified asset row and a matching entry in "
    "data/manufacturer_manual_registry.csv. No manufacturer or model applicability is "
    "inferred from a fault code."
)

missing_error_exports = [
    str(path.relative_to(ROOT)) for path in (SILVER_ERRORS_PATH, GOLD_ERRORS_PATH) if not path.is_file()
]
if error_data_source == "Local CSV snapshot" and missing_error_exports:
    st.error("Missing required Databricks CSV export(s): " + ", ".join(missing_error_exports))
    st.markdown(
        "Export each query result as CSV from Databricks; do not edit or recreate the "
        "Bronze/Silver/Gold tables."
    )
    st.code(
        "%sql\n"
        "SELECT machine_id, fault_code, symptom, reported_date\n"
        "FROM workspace.default.silver_error_logs;\n\n"
        "%sql\n"
        "SELECT error_rank, fault_code, occurrence_count\n"
        "FROM workspace.default.gold_top5_errors\n"
        "ORDER BY error_rank;",
        language="sql",
    )
    st.caption(
        "Save the first export as data/silver_error_logs.csv and the second as "
        "data/gold_top5_errors.csv. The Silver file must be the cleaned, deduplicated "
        "table export; the Gold file must contain five ranked rows."
    )
else:
    try:
        if error_data_source == "Live Databricks SQL":
            if st.button("Refresh live Databricks data"):
                st.session_state.pop("live_error_data", None)
                st.session_state.pop("selected_fault_analysis", None)

            if "live_error_data" not in st.session_state:
                st.session_state["live_error_data"] = (
                    load_validated_live_errors()
                )

            silver_logs, top_errors = st.session_state["live_error_data"]

        else:
            silver_logs, top_errors = load_error_exports(
                SILVER_ERRORS_PATH, GOLD_ERRORS_PATH
            )
    except ExportValidationError as exc:
        st.error(f"Invalid Databricks CSV export: {exc}")
    except OSError as exc:
        st.error(f"Could not read Databricks CSV exports: {exc}")
    except Exception:
        st.error(
            "Data retrieval failed. Check Databricks authentication, "
            "warehouse status and connection settings."
        )
    else:
        st.subheader("Top 5 machine errors")
        st.dataframe(top_errors, hide_index=True, use_container_width=True)
        st.caption(f"Gold data source: {error_data_source}")
        counts_by_fault = {
            str(row["fault_code"]): int(row["occurrence_count"]) for row in top_errors
        }
        selected_fault = st.selectbox(
            "Select a fault code",
            options=list(counts_by_fault),
            format_func=lambda code: f"{code} ({counts_by_fault[code]} occurrences)",
            key="error_fault_code",
        )
        related_logs = [row for row in silver_logs if row["fault_code"] == selected_fault]
        st.caption(f"Silver machine error logs for {selected_fault} (structured evidence)")
        st.dataframe(related_logs, hide_index=True, use_container_width=True)
        machine_options = sorted({row["machine_id"] for row in related_logs})
        if machine_options:
            selected_machine = st.selectbox(
                "Select a machine with this fault",
                options=machine_options,
                key="error_machine_id",
            )
            machine_logs = [
                row for row in related_logs if row["machine_id"] == selected_machine
            ]
            st.write(
                "**Reported symptoms:**",
                "; ".join(dict.fromkeys(row["symptom"] for row in machine_logs)),
            )
            analyze_fault = st.button(
                "Search verified manufacturer manual",
                type="primary",
                key="analyze_selected_fault",
            )
            result_key = "selected_fault_analysis"
            if analyze_fault:
                fault_result = {
                    "fault_code": selected_fault,
                    "machine_id": selected_machine,
                    "asset": None,
                    "manual": None,
                    "evidence": [],
                    "historical_logs": related_logs,
                    "answer": None,
                    "part": None,
                    "error": None,
                    "manual_unavailable": False,
                    "inventory_error": None,
                }
                try:
                    registry = load_asset_registry(ASSET_REGISTRY_PATH)
                except FileNotFoundError:
                    fault_result["manual_unavailable"] = True
                    fault_result["error"] = (
                        "data/machine_asset_registry.csv is missing; manufacturer/model "
                        "applicability cannot be verified."
                    )
                except (OSError, ExportValidationError) as exc:
                    fault_result["manual_unavailable"] = True
                    fault_result["error"] = f"Machine asset registry is invalid: {exc}"
                else:
                    asset = registry.get(selected_machine)
                    fault_result["asset"] = asset
                    if asset is None:
                        fault_result["manual_unavailable"] = True
                        fault_result["error"] = (
                            f"No verified manufacturer/model mapping exists for {selected_machine}."
                        )
                    else:
                        historical_logs = []
                        for log in related_logs:
                            log_asset = registry.get(log["machine_id"])
                            if (
                                log_asset
                                and log_asset["machine_model"].casefold()
                                == asset["machine_model"].casefold()
                                and log_asset["manufacturer"].casefold()
                                == asset["manufacturer"].casefold()
                                and log_asset["equipment_type"].casefold()
                                == asset["equipment_type"].casefold()
                            ):
                                historical_logs.append(log)
                        fault_result["historical_logs"] = historical_logs
                        try:
                            manual_registry = load_manual_registry(MANUAL_REGISTRY_PATH)
                        except FileNotFoundError:
                            fault_result["manual_unavailable"] = True
                        except (OSError, ExportValidationError) as exc:
                            fault_result["manual_unavailable"] = True
                            fault_result["error"] = f"Manufacturer manual registry is invalid: {exc}"
                        else:
                            try:
                                manual = supported_manual_for_asset(
                                    asset,
                                    manual_registry,
                                    ROOT / "manuals",
                                    MANUAL_INDEX_DIR,
                                )
                            except ValueError as exc:
                                fault_result["manual_unavailable"] = True
                                fault_result["error"] = str(exc)
                            else:
                                fault_result["manual"] = manual
                                if manual is None:
                                    fault_result["manual_unavailable"] = True
                                else:
                                    symptoms = "; ".join(
                                        dict.fromkeys(row["symptom"] for row in machine_logs)
                                    )
                                    query = (
                                        f"Manufacturer: {asset['manufacturer']}; "
                                        f"machine model: {asset['machine_model']}; "
                                        f"equipment type: {asset['equipment_type']}; "
                                        f"fault code: {selected_fault}; "
                                        f"reported symptoms: {symptoms}. "
                                        "Treat historical logs as observations, not a diagnosis."
                                    )
                                    try:
                                        docs, vectors, bm25, encoder = load_search_for_index(
                                            str(manual["chunks_path"]),
                                            str(manual["embeddings_path"]),
                                        )
                                        clean_symptoms = symptoms.replace(
                                            "(synthetic demonstration)", ""
                                        ).strip()

                                        retrieval_query = (
                                            f"{clean_symptoms}. "
                                            "Fault finding, troubleshooting, possible causes, "
                                            "remedies, corrective maintenance and repair."
                                        )

                                        fault_result["evidence"] = hybrid_retrieve(
                                            retrieval_query,
                                            docs,
                                            vectors,
                                            bm25,
                                            encoder,
                                            top_k=10,
                                        )
                                        if not fault_result["evidence"]:
                                            fault_result["manual_unavailable"] = True
                                        elif not key:
                                            fault_result["error"] = (
                                                "Manual evidence was retrieved. Set GEMINI_API_KEY "
                                                "to generate grounded remedial steps."
                                            )
                                        else:
                                            answer = generate_fault_answer(
                                                query,
                                                fault_result["evidence"],
                                                key,
                                                fault_result["historical_logs"],
                                                str(manual["document_applicability"]),
                                            )
                                            fault_result["answer"] = answer
                                            replacement_name = supported_replacement_name(
                                                answer, fault_result["evidence"]
                                            )
                                            if replacement_name:
                                                try:
                                                    live_parts = lookup_live_mcp_inventory(
                                                        asset["machine_model"],
                                                        replacement_name,
                                                    )
                                                    fault_result["part"] = exact_compatible_part(
                                                        replacement_name,
                                                        asset["machine_model"],
                                                        live_parts,
                                                    )
                                                except Exception as exc:
                                                    fault_result["inventory_error"] = (
                                                        f"Live MCP inventory lookup failed: "
                                                        f"{type(exc).__name__}: {exc}"
                                                    )
                                    except Exception as exc:
                                        fault_result["error"] = (
                                            f"Manufacturer manual analysis failed: "
                                            f"{type(exc).__name__}: {exc}"
                                        )
                st.session_state[result_key] = fault_result

            fault_result = st.session_state.get(result_key)
            if fault_result and (
                fault_result["fault_code"] == selected_fault
                and fault_result["machine_id"] == selected_machine
            ):
                st.subheader("Fault analysis")
                st.write(
                    f"**Machine:** {selected_machine} · **Fault code:** {selected_fault}"
                )
                st.warning(
                    "A fault code and reported symptom do not confirm a root cause."
                )
                if fault_result["asset"]:
                    asset = fault_result["asset"]
                    manufacturer = asset["manufacturer"] or "not verified"
                    st.write(
                        f"**Registered manufacturer/model:** {manufacturer} · "
                        f"{asset['machine_model']} · {asset['equipment_type']}"
                    )
                if fault_result["error"]:
                    st.info(fault_result["error"])
                if fault_result["manual_unavailable"]:
                    st.error("Verified manufacturer manual unavailable.")
                if fault_result["manual"]:
                    st.caption(
                        "Verified document applicability: "
                        f"{fault_result['manual']['document_applicability']}"
                    )
                if fault_result["historical_logs"]:
                    st.markdown("**Historical Silver error-log evidence**")
                    st.dataframe(
                        fault_result["historical_logs"],
                        hide_index=True,
                        use_container_width=True,
                    )
                if fault_result["answer"]:
                    st.markdown(fault_result["answer"])
                    cited_pages = {
                        int(page)
                        for page in re.findall(
                            r"\[PDF Page\s+(\d+)\]", fault_result["answer"]
                        )
                    }
                    retrieved_pages = {
                        passage["page"] for passage in fault_result["evidence"]
                    }
                    if cited_pages and cited_pages <= retrieved_pages:
                        st.success(
                            "Citation-format check passed: cited page numbers were retrieved. "
                            "This does not independently verify each maintenance claim."
                        )
                    else:
                        st.warning(
                            "Citation check incomplete: citations are missing or do not match "
                            "retrieved manual pages."
                        )
                if fault_result["evidence"]:
                    st.markdown("**Manufacturer PDF evidence**")
                    for passage in fault_result["evidence"]:
                        with st.expander(
                            f"PDF page {passage['page']} · {passage['chunk_id']} "
                            f"· RRF {passage['rrf_score']}"
                        ):
                            st.write(passage["text"])
                    evidence_pages = sorted(
                        {passage["page"] for passage in fault_result["evidence"]}
                    )
                    selected_pdf_page = st.selectbox(
                        f"Open {fault_result['manual']['manufacturer']} manufacturer PDF page",
                        options=evidence_pages,
                        key="fault_manual_page",
                    )
                    st.image(
                        pdf_page_png(
                            selected_pdf_page,
                            str(fault_result["manual"]["manual_path"]),
                        ),
                        caption=(
                            f"{fault_result['manual']['manufacturer']} manufacturer manual, "
                            f"PDF page {selected_pdf_page}"
                        ),
                    )
                if fault_result["inventory_error"]:
                    st.error(fault_result["inventory_error"])
                elif fault_result["answer"]:
                    part = fault_result["part"]
                    if part is None:
                        st.info(
                            "No replacement part was both explicitly supported by the manual "
                            "and exactly matched to a live compatible inventory entry."
                        )
                    else:
                        current_status = stock_status(part)
                        st.markdown("**Live compatible inventory result (FastMCP → FastAPI → SQL Server)**")
                        quantity = st.number_input(
                            "Requested quantity",
                            min_value=1,
                            max_value=1000,
                            value=1,
                            step=1,
                            key="prototype_order_quantity",
                        )
                        stock_quantity = int(part["stock_qty"])
                        quantity_available = stock_quantity >= int(quantity)
                        st.dataframe(
                            [
                                {
                                    "part_id": part.get("part_id"),
                                    "part_name": part.get("part_name"),
                                    "available_quantity": part.get("stock_qty"),
                                    "warehouse": part.get("warehouse"),
                                    "stock_status": current_status,
                                    "requested_quantity_status": (
                                        "AVAILABLE"
                                        if quantity_available
                                        else "INSUFFICIENT STOCK"
                                    ),
                                }
                            ],
                            hide_index=True,
                            use_container_width=True,
                        )
                        if quantity_available:
                            st.success(
                                "AVAILABLE: live stock covers the requested quantity; "
                                "no order was offered."
                            )
                        else:
                            st.warning(
                                f"Insufficient live stock for {int(quantity)} requested unit(s). "
                                f"Current stock: {stock_quantity}. "
                                "This is an internal prototype purchase request only; "
                                "no supplier purchase will be placed."
                            )
                            confirmation_key = (
                                f"confirm_order_{selected_machine}_{selected_fault}_"
                                f"{part['part_id']}_{quantity}"
                            )
                            confirmed = st.checkbox(
                                "I explicitly confirm creating this internal prototype request.",
                                key=confirmation_key,
                            )
                            place_order = st.button(
                                "Place Order",
                                disabled=not confirmed,
                                key="place_prototype_order",
                            )
                            if place_order:
                                if not order_submission_allowed(
                                    stock_quantity, int(quantity), confirmed
                                ):
                                    st.error(
                                        "Order requires explicit confirmation and insufficient stock."
                                    )
                                else:
                                    request_key = (
                                        f"prototype_request_id_{selected_machine}_"
                                        f"{selected_fault}_{part['part_id']}_{quantity}"
                                    )
                                    request_id = st.session_state.setdefault(
                                        request_key, str(uuid.uuid4())
                                    )
                                    try:
                                        order = create_live_mcp_order(
                                            request_id,
                                            selected_machine,
                                            selected_fault,
                                            str(part["part_id"]),
                                            str(fault_result["asset"]["machine_model"]),
                                            int(quantity),
                                            confirmed,
                                        )
                                    except Exception as exc:
                                        st.error(
                                            f"Order creation failed: {type(exc).__name__}: {exc}"
                                        )
                                    else:
                                        st.success(
                                            f"Saved prototype request · Order ID "
                                            f"{order['order_id']} · "
                                            f"{order.get('order_status', 'status unavailable')}"
                                        )
