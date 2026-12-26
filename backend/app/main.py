"""Minimal read-only FastAPI for the capstone prototype."""

import logging
from typing import Literal

from fastapi import FastAPI, HTTPException, Query
import pyodbc

from app.db import select

log = logging.getLogger(__name__)
app = FastAPI(
    title='Manufacturing Maintenance API',
    description='Read-only APIs for synthetic capstone data: machines, tickets, and spare parts.',
    version='0.1.0',
)


def query_db(sql: str, parameters: tuple = ()) -> list[dict]:
    try:
        return select(sql, parameters)
    except pyodbc.Error:
        log.exception('Database connection or query failed')
        raise HTTPException(
            status_code=503,
            detail='Database unavailable. Check SQL Server, .env DB_SERVER and ODBC driver.'
        ) from None


@app.get('/')
def index():
    return {'message': 'Manufacturing Maintenance API', 'documentation': '/docs'}


@app.get('/health')
def health():
    query_db('SELECT 1 AS connected')
    return {'status': 'ok', 'database': 'connected'}


@app.get('/api/machines')
def machines():
    return query_db('''
        SELECT machine_id, machine_type, model, plant_area,
               commissioned_year, operational_status
        FROM dbo.Machines ORDER BY machine_id
    ''')


@app.get('/api/machines/{machine_id}')
def machine_detail(machine_id: str):
    rows = query_db('SELECT * FROM dbo.Machines WHERE machine_id = ?', (machine_id,))
    if not rows:
        raise HTTPException(status_code=404, detail='Machine not found')
    return rows[0]


@app.get('/api/tickets')
def tickets(
    status: Literal['Open', 'Resolved'] | None = None,
    limit: int = Query(100, ge=1, le=100),
):
    # limit is validated as an integer (1..100), not accepted as SQL text.
    sql = f'''SELECT TOP ({limit}) ticket_id, machine_id, fault_code, symptom,
                      root_cause, resolution, part_id, status, priority,
                      reported_date, resolved_date, data_origin
              FROM dbo.MaintenanceTickets'''
    params: tuple = ()
    if status:
        sql += ' WHERE status = ?'
        params = (status,)
    sql += ' ORDER BY ticket_id'
    return query_db(sql, params)


@app.get('/api/tickets/{ticket_id}')
def ticket_detail(ticket_id: str):
    rows = query_db('SELECT * FROM dbo.MaintenanceTickets WHERE ticket_id = ?', (ticket_id,))
    if not rows:
        raise HTTPException(status_code=404, detail='Ticket not found')
    return rows[0]


@app.get('/api/parts')
def parts(low_stock_only: bool = False):
    sql = '''SELECT part_id, part_name, compatible_model, stock_qty,
                    reorder_level, warehouse, rack, unit
             FROM dbo.SpareParts'''
    if low_stock_only:
        sql += ' WHERE stock_qty <= reorder_level'
    sql += ' ORDER BY part_id'
    return query_db(sql)


@app.get('/api/parts/{part_id}')
def part_detail(part_id: str):
    rows = query_db('SELECT * FROM dbo.SpareParts WHERE part_id = ?', (part_id,))
    if not rows:
        raise HTTPException(status_code=404, detail='Part not found')
    return rows[0]
