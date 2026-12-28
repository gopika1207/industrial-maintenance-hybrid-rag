
CREATE OR REFRESH MATERIALIZED VIEW gold_top5_errors AS

WITH error_counts AS (
    SELECT
        fault_code,
        COUNT(*) AS occurrence_count
    FROM workspace.default.silver_error_logs
    GROUP BY fault_code
),
ranked AS (
    SELECT
        fault_code,
        occurrence_count,
        ROW_NUMBER() OVER (
            ORDER BY occurrence_count DESC, fault_code
        ) AS error_rank
    FROM error_counts
)

SELECT
    error_rank,
    fault_code,
    occurrence_count
FROM ranked
WHERE error_rank <= 5;
