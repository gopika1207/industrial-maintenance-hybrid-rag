
CREATE OR REFRESH MATERIALIZED VIEW silver_error_logs AS

WITH cleaned AS (
    SELECT
        TRIM(CAST(machine_id AS STRING)) AS machine_id,
        UPPER(TRIM(CAST(fault_code AS STRING))) AS fault_code,
        TRIM(CAST(symptom AS STRING)) AS symptom,
        TRY_CAST(reported_date AS TIMESTAMP) AS reported_date
    FROM workspace.default.bronze_tickets
)

SELECT DISTINCT
    machine_id,
    fault_code,
    symptom,
    reported_date
FROM cleaned
WHERE machine_id IS NOT NULL
  AND machine_id <> ''
  AND fault_code IS NOT NULL
  AND fault_code <> ''
  AND reported_date IS NOT NULL;
