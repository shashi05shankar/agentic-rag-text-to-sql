-- Runs once on first container start (docker-entrypoint-initdb.d).
-- Creates the schema, and a least-privilege role the Text-to-SQL agent connects as.
CREATE TABLE IF NOT EXISTS documents (
    doc_id         TEXT PRIMARY KEY,
    doc_type       TEXT NOT NULL,
    primary_entity TEXT NOT NULL,
    document_date  DATE NOT NULL,
    total          NUMERIC(12, 2) NOT NULL,
    currency       TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS line_items (
    doc_id      TEXT NOT NULL REFERENCES documents(doc_id),
    line_no     INTEGER NOT NULL,
    vendor      TEXT,
    description TEXT NOT NULL,
    amount      NUMERIC(12, 2) NOT NULL,
    line_date   DATE,
    PRIMARY KEY (doc_id, line_no)
);

-- Read-only agent role: SELECT on the two business tables and nothing else.
-- Dev-only password; override via the compose env / a secret manager outside dev.
CREATE ROLE rag_readonly LOGIN PASSWORD 'rag_readonly';
REVOKE ALL ON SCHEMA public FROM PUBLIC;
GRANT USAGE ON SCHEMA public TO rag_readonly;
GRANT SELECT ON documents, line_items TO rag_readonly;
ALTER ROLE rag_readonly SET default_transaction_read_only = on;
ALTER ROLE rag_readonly SET statement_timeout = '5s';
ALTER ROLE rag_readonly CONNECTION LIMIT 10;
