CREATE OR REFRESH STREAMING TABLE bronze_tickets AS
SELECT *
FROM STREAM read_files(
    '/Volumes/workspace/default/manufacturing_raw/tickets/',
    format => 'csv',
    header => true,
    fileNamePattern => '*maintenance_tickets.csv'
);
