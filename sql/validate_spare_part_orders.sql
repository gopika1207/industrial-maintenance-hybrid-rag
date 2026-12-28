SET NOCOUNT ON;

DECLARE @table_id INT = OBJECT_ID(N'dbo.SparePartOrders', N'U');

IF @table_id IS NULL
BEGIN
    SELECT N'TABLE_MISSING' AS validation_status,
           N'dbo.SparePartOrders does not exist; review the create script before applying it.' AS details;
    RETURN;
END;

DECLARE @expected TABLE
(
    column_name SYSNAME NOT NULL,
    type_name SYSNAME NOT NULL,
    max_length SMALLINT NOT NULL,
    scale TINYINT NOT NULL
);

INSERT INTO @expected (column_name, type_name, max_length, scale)
VALUES
    (N'OrderID', N'bigint', 8, 0),
    (N'MachineID', N'nvarchar', 200, 0),
    (N'FaultCode', N'nvarchar', 200, 0),
    (N'PartID', N'nvarchar', 200, 0),
    (N'Quantity', N'int', 4, 0),
    (N'OrderStatus', N'nvarchar', 60, 0),
    (N'CreatedAt', N'datetime2', 7, 3),
    (N'RequestId', N'uniqueidentifier', 16, 0);

IF EXISTS
(
    SELECT 1
    FROM @expected AS e
    LEFT JOIN sys.columns AS c
        ON c.object_id = @table_id
       AND c.name = e.column_name
    LEFT JOIN sys.types AS t
        ON t.user_type_id = c.user_type_id
    WHERE c.column_id IS NULL
       OR t.name <> e.type_name
       OR c.max_length <> e.max_length
       OR c.scale <> e.scale
       OR c.is_nullable <> 0
)
    ;THROW 51000, 'dbo.SparePartOrders has missing or incompatible required columns.', 1;

IF COLUMNPROPERTY(@table_id, N'OrderID', 'IsIdentity') <> 1
    ;THROW 51001, 'dbo.SparePartOrders.OrderID must be an IDENTITY column.', 1;

IF NOT EXISTS
(
    SELECT 1
    FROM sys.indexes AS i
    INNER JOIN sys.index_columns AS ic
        ON ic.object_id = i.object_id
       AND ic.index_id = i.index_id
       AND ic.key_ordinal = 1
    INNER JOIN sys.columns AS c
        ON c.object_id = ic.object_id
       AND c.column_id = ic.column_id
    WHERE i.object_id = @table_id
      AND i.is_primary_key = 1
      AND c.name = N'OrderID'
      AND
      (
          SELECT COUNT(*)
          FROM sys.index_columns AS key_columns
          WHERE key_columns.object_id = i.object_id
            AND key_columns.index_id = i.index_id
            AND key_columns.key_ordinal > 0
      ) = 1
)
    ;THROW 51004, 'dbo.SparePartOrders.OrderID must be its single-column primary key.', 1;

IF NOT EXISTS
(
    SELECT 1
    FROM sys.indexes AS i
    INNER JOIN sys.index_columns AS ic
        ON ic.object_id = i.object_id
       AND ic.index_id = i.index_id
       AND ic.key_ordinal = 1
    INNER JOIN sys.columns AS c
        ON c.object_id = ic.object_id
       AND c.column_id = ic.column_id
    WHERE i.object_id = @table_id
      AND i.is_unique = 1
      AND c.name = N'RequestId'
      AND
      (
          SELECT COUNT(*)
          FROM sys.index_columns AS key_columns
          WHERE key_columns.object_id = i.object_id
            AND key_columns.index_id = i.index_id
            AND key_columns.key_ordinal > 0
      ) = 1
)
    ;THROW 51002, 'dbo.SparePartOrders.RequestId must have a unique single-column index.', 1;

IF NOT EXISTS
(
    SELECT 1
    FROM sys.default_constraints AS dc
    INNER JOIN sys.columns AS c
        ON c.object_id = dc.parent_object_id
       AND c.column_id = dc.parent_column_id
    WHERE dc.parent_object_id = @table_id
      AND c.name = N'CreatedAt'
)
    ;THROW 51003, 'dbo.SparePartOrders.CreatedAt must have a database default.', 1;

SELECT N'VALID' AS validation_status,
       N'dbo.SparePartOrders matches the API-required schema.' AS details;

SELECT c.name AS column_name,
       t.name AS data_type,
       c.max_length,
       c.precision,
       c.scale,
       c.is_nullable,
       COLUMNPROPERTY(@table_id, c.name, 'IsIdentity') AS is_identity,
       dc.definition AS default_definition
FROM sys.columns AS c
INNER JOIN sys.types AS t
    ON t.user_type_id = c.user_type_id
LEFT JOIN sys.default_constraints AS dc
    ON dc.parent_object_id = c.object_id
   AND dc.parent_column_id = c.column_id
WHERE c.object_id = @table_id
ORDER BY c.column_id;
