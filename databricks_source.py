import os
from databricks import sql
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from maintenance_workflows import load_error_exports


def load_live_errors():
    with sql.connect(
        server_hostname=os.environ["DATABRICKS_SERVER_HOSTNAME"],
        http_path=os.environ["DATABRICKS_HTTP_PATH"],
        auth_type="databricks-oauth",
    ) as connection:

        with connection.cursor() as cursor:

            cursor.execute("""
                SELECT machine_id, fault_code, symptom,
                       CAST(reported_date AS STRING) AS reported_date
                FROM workspace.default.silver_error_logs
            """)

            silver_logs = [
                row.asDict() for row in cursor.fetchall()
            ]

            cursor.execute("""
                SELECT error_rank, fault_code, occurrence_count
                FROM workspace.default.gold_top5_errors
                ORDER BY error_rank
            """)

            top_errors = [
                row.asDict() for row in cursor.fetchall()
            ]

    return silver_logs, top_errors
def load_validated_live_errors():
    silver, gold = load_live_errors()

    with TemporaryDirectory() as folder:
        silver_path = Path(folder) / "silver_live.csv"
        gold_path = Path(folder) / "gold_live.csv"

        datasets = [
            (
                silver_path,
                silver,
                ["machine_id", "fault_code",
                 "symptom", "reported_date"],
            ),
            (
                gold_path,
                gold,
                ["error_rank", "fault_code",
                 "occurrence_count"],
            ),
        ]

        for path, rows, columns in datasets:
            with path.open(
                "w", newline="", encoding="utf-8"
            ) as file:
                writer = csv.DictWriter(
                    file, fieldnames=columns
                )
                writer.writeheader()
                writer.writerows(rows)

        return load_error_exports(
            silver_path, gold_path
        )