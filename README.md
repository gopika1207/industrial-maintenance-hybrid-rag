# Industrial Maintenance Copilot

A local Streamlit prototype for searching equipment manuals, investigating recurring faults and checking spare parts. The sample inventory and fault exports support demonstrations. The order workflow can write to SQL Server when configured.

## Architecture

- `app.py` ranks manual passages with BM25 and MiniLM embeddings, then combines both rankings with reciprocal rank fusion. Gemini can generate answers from retrieved passages. Use the PDF viewer to check cited pages.
- `databricks_pipeline/` contains the silver error log and gold top-five SQL queries. The app reads their CSV exports under `data/`. `maintenance_workflows.py` links faults to assets and checks manufacturer, equipment type, model and document mappings.
- Inventory reads can use the JSON snapshot, FastAPI directly or FastMCP over HTTP. The live path is Streamlit → `mcp_server.py` (8002) → `inventory_api.py` (8001) → SQL Server. Confirmed prototype orders require live services and insufficient stock. A request ID protects against duplicate submissions.
- The original read-only services under `backend/` and `mcp/` remain for compatibility. Use the root entry points below for the current workflow.

## Current approach and next steps

| Area | Current implementation | Proposed improvement |
| --- | --- | --- |
| Retrieval | BM25 and vector rankings merged by rank | Compare against semantic search on held-out prompts before tuning weights |
| Fault data | Manually exported CSV pair | Automate paired exports and validate freshness and counts |
| Manuals | Local files matched by registry | Record approved versions, checksums and reuse permissions |
| Orders | Confirmation and request IDs with simulated tests | Verify concurrency, rollback and database permissions on an isolated instance |

## Databricks pipeline

The included CSVs let teammates skip Databricks. To regenerate them, configure a SQL pipeline targeting catalog `workspace` and schema `default`. Provide `workspace.default.bronze_tickets` with `machine_id`, `fault_code`, `symptom` and `reported_date`. If using another target, update the qualified references in both SQL sources.

1. Add [silver_error_logs.sql](databricks_pipeline/silver_error_logs.sql) to normalize codes, parse timestamps, remove duplicates and filter incomplete keys.
2. Add [the gold query](databricks_pipeline/4.%20gold_top5_errors.sql) to rank the five most frequent codes. Run the pipeline and check both materialized views.
3. Export the silver view and gold view with column headers as `data/silver_error_logs.csv` and `data/gold_top5_errors.csv`. Sort gold by error_rank. Use the same snapshot for both. Keep private exports outside Git and review machine mappings before replacing demo rows.

## Start on Windows

After checking out this branch, run from the repository root with Python 3.12. Activate the same environment in each terminal.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
New-Item -ItemType Directory -Force manuals | Out-Null
```

### Local documents and UI

Use only documents approved for local indexing. Both PDF files and the generated indexes are ignored by Git. The UI requires the ABB PDF and its index at startup. For Grundfos, verify CR 1 coverage against the guide before enabling D03. Place the authorized PDFs at the paths below. Use a cached MiniLM model or allow the initial model download. Skip builds whose outputs already exist.

    python build_manual_index.py --pdf manuals/ABB_Motor_English.pdf --index-name abb_en
    python build_manual_index.py --pdf manuals/Grundfos_CR_CRI_CRN.pdf --index-name grundfos_cr_cri_crn

The reserved name abb_en writes data/abb_manual_chunks_en.jsonl and data/abb_embeddings_en.npy. The optional pump build writes to data/manual_indexes/. Existing files are protected against overwrites. Check page labels if editions change.

Launch with python -m streamlit run app.py. Choose **Offline JSON snapshot** for local inventory. For optional Gemini answers use the password widget or GEMINI_API_KEY in the process environment. Gemini requires internet access. Send only approved excerpts.

ABB-MOTOR uses general motor guidance. For a synthetic Grundfos CR 1 example choose D03 and DEMO-GRUNDFOS-001. CP-DEMO-100 has no verified manual and the app abstains.

See [the manual index guide](MANUAL_INDEX_WORKFLOW.md) for PDF provenance, index generation and registry rules.

### Optional live services

Use an isolated SQL Server demo database with an installed ODBC driver and a populated parts table exposing `part_id`, `part_name`, `compatible_model`, `stock_qty` and `warehouse`. Set `SQL_SERVER_CONNECTION_STRING` and `SQL_PARTS_TABLE` in the API process environment. Keep credentials outside Git. Review `sql/create_spare_part_orders.sql` before applying it and check the schema with `sql/validate_spare_part_orders.sql`. Both scripts target the default `dbo.SparePartOrders`. Align them with any `SQL_ORDERS_TABLE` override.

For the test-only table set `$env:SQL_ORDERS_TABLE = "dbo.TEST_ONLY_SparePartOrders"` in the API terminal after verifying the schema. Start each command in a separate activated terminal and select the corresponding live mode in Streamlit.

```powershell
python -m uvicorn inventory_api:app --host 127.0.0.1 --port 8001
python mcp_server.py
```

## Offline checks and project status

```powershell
$env:HF_HUB_OFFLINE = "1"
python -m unittest discover -s tests -v
# Requires the cached MiniLM model
python evaluation/evaluate_rag.py --skip-mcp
```

All 28 workflow tests passed with local reference files. Without those files, 26 passed and two Grundfos reference tests skipped. Those tests expect the 116-chunk reference index and page 13 fault table. A synthetic ABB index build and Streamlit startup also passed. On 12 labelled ABB prompts, hybrid retrieval found a relevant page in the top five for 11 prompts. This measures retrieval only. Generated reports stay under `evaluation/results/` and are ignored by Git.

Live SQL order creation has not been verified. The tests use simulated dependencies for database and service calls. Live Gemini responses, SQL writes, networked MCP and Databricks execution remain unverified in this integration. Review manual redistribution permissions before publishing the PDFs and extracted passages.
