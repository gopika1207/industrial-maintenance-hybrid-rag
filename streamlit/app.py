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

import asyncio
import json
import os
import re
from urllib import request as urlrequest
from pathlib import Path

import numpy as np
import pymupdf
import streamlit as st
from google import genai
from google.genai import types
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent
MANUAL_PATH = ROOT / "manuals" / "ABB_Motor_English.pdf"
CHUNKS_PATH = ROOT / "data" / "abb_manual_chunks_en.jsonl"
EMBEDDINGS_PATH = ROOT / "data" / "abb_embeddings_en.npy"
INVENTORY_PATH = ROOT / "data" / "inventory_snapshot.json"
PARTS_API_URL = "http://127.0.0.1:8001/api/parts"
MCP_HTTP_URL = "http://127.0.0.1:8002/mcp"
MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
GEMINI_MODEL_ID = "gemini-3.5-flash-lite"

st.set_page_config(page_title="Industrial Maintenance Copilot", page_icon="🛠️", layout="wide")


def tokenize(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", s.lower())


@st.cache_resource(show_spinner="Loading manual search model (first run may download weights)…")
def load_search():
    with CHUNKS_PATH.open("r", encoding="utf-8") as handle:
        docs = [json.loads(line) for line in handle if line.strip()]
    vectors = np.load(EMBEDDINGS_PATH, allow_pickle=False)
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
    return rows


@st.cache_data(show_spinner=False)
def pdf_page_png(pdf_page: int) -> bytes:
    with pymupdf.open(str(MANUAL_PATH)) as pdf:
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
        stock = int(part.get("stock_qty") or 0)
        reorder = int(part.get("reorder_level") or 0)
        if stock <= 0:
            status = "OUT OF STOCK"
        elif stock <= reorder:
            status = "REORDER REQUIRED"
        else:
            status = "AVAILABLE"
        found.append({**part, "stock_status": status})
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
