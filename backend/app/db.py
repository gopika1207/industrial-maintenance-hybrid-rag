"""Read-only SQL Server connection and result helpers."""

import os
from contextlib import closing
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path

import pyodbc
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[1] / '.env')


def connection_string() -> str:
    server = os.getenv('DB_SERVER', 'localhost')
    database = os.getenv('DB_DATABASE', 'ManufacturingMaintenanceDB')
    driver = os.getenv('DB_DRIVER', 'ODBC Driver 18 for SQL Server')
    trusted = os.getenv('DB_TRUSTED_CONNECTION', 'yes')
    encrypt = os.getenv('DB_ENCRYPT', 'yes')
    trust_cert = os.getenv('DB_TRUST_SERVER_CERTIFICATE', 'yes')
    return (
        f'DRIVER={{{driver}}};SERVER={server};DATABASE={database};'
        f'Trusted_Connection={trusted};Encrypt={encrypt};'
        f'TrustServerCertificate={trust_cert};'
    )


def get_connection():
    return pyodbc.connect(connection_string(), timeout=5)


def _to_json(value):
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, Decimal):
        return float(value)
    return value


def select(sql: str, parameters: tuple = ()) -> list[dict]:
    with closing(get_connection()) as con:
        cursor = con.cursor()
        cursor.execute(sql, *parameters)
        names = [d[0] for d in cursor.description]
        return [dict(zip(names, (_to_json(v) for v in row))) for row in cursor.fetchall()]
