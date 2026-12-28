IF OBJECT_ID(N'dbo.SparePartOrders', N'U') IS NULL
BEGIN
    CREATE TABLE dbo.SparePartOrders
    (
        OrderID BIGINT IDENTITY(1,1) NOT NULL
            CONSTRAINT PK_SparePartOrders PRIMARY KEY,
        MachineID NVARCHAR(100) NOT NULL,
        FaultCode NVARCHAR(100) NOT NULL,
        PartID NVARCHAR(100) NOT NULL,
        Quantity INT NOT NULL
            CONSTRAINT CK_SparePartOrders_Quantity CHECK (Quantity BETWEEN 1 AND 1000),
        OrderStatus NVARCHAR(30) NOT NULL
            CONSTRAINT DF_SparePartOrders_OrderStatus DEFAULT N'PROTOTYPE_REQUEST',
        CreatedAt DATETIME2(3) NOT NULL
            CONSTRAINT DF_SparePartOrders_CreatedAt DEFAULT SYSUTCDATETIME(),
        RequestId UNIQUEIDENTIFIER NOT NULL
            CONSTRAINT UQ_SparePartOrders_RequestId UNIQUE
    );
END;
