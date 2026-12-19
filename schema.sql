CREATE TABLE IF NOT EXISTS documents (
  id TEXT PRIMARY KEY,
  filename TEXT NOT NULL,
  category TEXT NOT NULL,
  content TEXT,
  sha256 TEXT NOT NULL,
  uploaded_at TEXT NOT NULL,
  uploaded_by TEXT,
  source_notes TEXT
);

CREATE TABLE IF NOT EXISTS faulty_parts (
  id TEXT PRIMARY KEY,
  serial_number TEXT NOT NULL,
  serial_normalized TEXT NOT NULL,
  part_number TEXT,
  part_description TEXT,
  dealership TEXT,
  fault_date TEXT,
  vehicle_vin TEXT,
  source_filename TEXT,
  source_notes TEXT,
  created_at TEXT NOT NULL,
  created_by TEXT
);

CREATE INDEX IF NOT EXISTS idx_faulty_serial
ON faulty_parts(serial_normalized);

CREATE TABLE IF NOT EXISTS analysis_runs (
  id TEXT PRIMARY KEY,
  filename TEXT NOT NULL,
  analysis_type TEXT NOT NULL,
  result_json TEXT NOT NULL,
  created_at TEXT NOT NULL,
  created_by TEXT
);

CREATE TABLE IF NOT EXISTS chat_messages (
  id TEXT PRIMARY KEY,
  session_id TEXT NOT NULL,
  role TEXT NOT NULL,
  content TEXT NOT NULL,
  source_document_ids TEXT,
  created_at TEXT NOT NULL
);
