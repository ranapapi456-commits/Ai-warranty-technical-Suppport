import os
import json
import base64
import hashlib
from datetime import datetime, date
from typing import Any, Optional

import streamlit as st
import pandas as pd
import requests
from groq import Groq
from pypdf import PdfReader
from docx import Document as DocxDocument

# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------
st.set_page_config(
    page_title="Maintenance Intelligence",
    page_icon="🛠️",
    layout="wide",
    initial_sidebar_state="expanded",
)

GROQ_API_KEY = st.secrets.get("GROQ_API_KEY", os.getenv("GROQ_API_KEY", ""))
GROQ_MODEL = st.secrets.get("GROQ_MODEL", os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b"))

CF_ACCOUNT_ID = st.secrets.get("CF_ACCOUNT_ID", os.getenv("CF_ACCOUNT_ID", ""))
CF_D1_DATABASE_ID = st.secrets.get("CF_D1_DATABASE_ID", os.getenv("CF_D1_DATABASE_ID", ""))
CF_API_TOKEN = st.secrets.get("CF_API_TOKEN", os.getenv("CF_API_TOKEN", ""))

D1_API_URL = (
    f"https://api.cloudflare.com/client/v4/accounts/{CF_ACCOUNT_ID}"
    f"/d1/database/{CF_D1_DATABASE_ID}/query"
)

MAX_FILE_MB = int(os.getenv("MAX_FILE_MB", "20"))

# ---------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------
st.markdown(
    """
    <style>
    .block-container {padding-top: 1.5rem; max-width: 1500px;}
    [data-testid="stSidebar"] {background: #f5f7fb;}
    .small-muted {color: #64748b; font-size: .85rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------
# Cloudflare D1 helpers
# ---------------------------------------------------------------------
def d1_ready() -> bool:
    return bool(CF_ACCOUNT_ID and CF_D1_DATABASE_ID and CF_API_TOKEN)

def d1_query(sql: str, params: Optional[list] = None) -> list[dict]:
    """Run a parameterized SQL statement against Cloudflare D1."""
    if not d1_ready():
        raise RuntimeError("Cloudflare D1 is not configured. Add credentials to Streamlit secrets.")

    headers = {
        "Authorization": f"Bearer {CF_API_TOKEN}",
        "Content-Type": "application/json",
    }
    payload = {"sql": sql, "params": params or []}
    response = requests.post(D1_API_URL, headers=headers, json=payload, timeout=30)
    response.raise_for_status()
    body = response.json()

    if not body.get("success"):
        raise RuntimeError(f"D1 query failed: {body.get('errors', body)}")

    results = body.get("result", [])
    if not results:
        return []
    return results[0].get("results", [])

def init_db():
    statements = [
        """CREATE TABLE IF NOT EXISTS documents (
            id TEXT PRIMARY KEY,
            filename TEXT NOT NULL,
            category TEXT NOT NULL,
            content TEXT,
            sha256 TEXT NOT NULL,
            uploaded_at TEXT NOT NULL,
            uploaded_by TEXT,
            source_notes TEXT
        )""",
        """CREATE TABLE IF NOT EXISTS faulty_parts (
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
        )""",
        """CREATE INDEX IF NOT EXISTS idx_faulty_serial ON faulty_parts(serial_normalized)""",
        """CREATE TABLE IF NOT EXISTS analysis_runs (
            id TEXT PRIMARY KEY,
            filename TEXT NOT NULL,
            analysis_type TEXT NOT NULL,
            result_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            created_by TEXT
        )""",
        """CREATE TABLE IF NOT EXISTS chat_messages (
            id TEXT PRIMARY KEY,
            session_id TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            source_document_ids TEXT,
            created_at TEXT NOT NULL
        )""",
    ]
    for statement in statements:
        d1_query(statement)

def new_id(prefix: str) -> str:
    return f"{prefix}_{hashlib.sha256(os.urandom(24)).hexdigest()[:18]}"

def save_analysis(filename: str, analysis_type: str, result: dict, user: str = "default"):
    d1_query(
        "INSERT INTO analysis_runs (id, filename, analysis_type, result_json, created_at, created_by) VALUES (?, ?, ?, ?, ?, ?)",
        [new_id("run"), filename, analysis_type, json.dumps(result, ensure_ascii=False), datetime.utcnow().isoformat(), user],
    )

# ---------------------------------------------------------------------
# Groq client & Vision Scanner
# ---------------------------------------------------------------------
def get_groq_client():
    if not GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY is missing. Add it to Streamlit secrets.")
    return Groq(api_key=GROQ_API_KEY)

def extract_serial_from_image(image_file) -> dict:
    """Use Groq Vision (qwen3.8-27b) to extract serial number, part number, and VIN."""
    image_bytes = image_file.getvalue()
    b64_image = base64.b64encode(image_bytes).decode("utf-8")
    mime_type = image_file.type or "image/jpeg"

    prompt = (
        "Extract the faulty part details from this image. "
        "Return ONLY valid JSON with these exact keys: "
        '{"serial_number": "", "part_number": "", "vin": "", "raw_text": ""}. '
        "Leave a field as an empty string if not visible. Do not guess."
    )

    completion = get_groq_client().chat.completions.create(
        model="qwen/qwen3.8-27b",
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{mime_type};base64,{b64_image}"},
                    },
                ],
            }
        ],
        temperature=0.0,
        response_format={"type": "json_object"},
    )
    return json.loads(completion.choices[0].message.content)

# ---------------------------------------------------------------------
# File extraction & Chunking
# ---------------------------------------------------------------------
def extract_text(uploaded_file) -> str:
    name = uploaded_file.name.lower()
    raw = uploaded_file.getvalue()
    if len(raw) > MAX_FILE_MB * 1024 * 1024:
        raise ValueError(f"File exceeds the {MAX_FILE_MB} MB limit.")

    if name.endswith(".pdf"):
        reader = PdfReader(uploaded_file)
        return "\n".join(page.extract_text() or "" for page in reader.pages)

    if name.endswith(".docx"):
        doc = DocxDocument(uploaded_file)
        return "\n".join(p.text for p in doc.paragraphs)

    if name.endswith((".xlsx", ".xls", ".csv")):
        uploaded_file.seek(0)
        if name.endswith(".csv"):
            df = pd.read_csv(uploaded_file, dtype=str).fillna("")
        else:
            df = pd.read_excel(uploaded_file, dtype=str).fillna("")
        return "TABLE DATA:\n" + df.to_csv(index=False)

    if name.endswith((".png", ".jpg", ".jpeg")):
        scanned = extract_serial_from_image(uploaded_file)
        return scanned.get("raw_text", "")

    if name.endswith(".txt"):
        return raw.decode("utf-8", errors="replace")

    raise ValueError("Unsupported file. Use PDF, DOCX, XLSX, CSV, TXT, PNG, or JPG.")

def chunk_text(text: str, chunk_size: int = 1200, overlap: int = 200) -> list[str]:
    clean = " ".join(text.split())
    if not clean:
        return []
    chunks = []
    start = 0
    while start < len(clean):
        end = min(start + chunk_size, len(clean))
        chunks.append(clean[start:end])
        if end == len(clean):
            break
        start = max(end - overlap, start + 1)
    return chunks

def store_document(uploaded_file, category: str, notes: str = ""):
    content = extract_text(uploaded_file)
    if not content.strip():
        raise ValueError("No readable text was extracted from this file.")

    raw = uploaded_file.getvalue()
    sha = hashlib.sha256(raw).hexdigest()
    existing = d1_query("SELECT id, filename FROM documents WHERE sha256 = ?", [sha])
    if existing:
        return f"Duplicate file: already stored as {existing[0]['filename']}."

    doc_id = new_id("doc")
    d1_query(
        """INSERT INTO documents (id, filename, category, content, sha256, uploaded_at, uploaded_by, source_notes)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
        [doc_id, uploaded_file.name, category, content, sha, datetime.utcnow().isoformat(), "default", notes],
    )
    return f"Stored {uploaded_file.name} ({len(chunk_text(content))} text chunks prepared; document text saved in D1)."

# ---------------------------------------------------------------------
# Internal-only chunk retrieval
# ---------------------------------------------------------------------
def retrieve_internal_context(question: str, limit: int = 10) -> list[dict]:
    """Retrieve matching documents and extract the most relevant text chunks."""
    stop_words = {"what", "when", "where", "which", "that", "this", "with", "from", "have", "does", "manual", "booklet"}
    words = [w.strip(".,?!:;()[]{}\"'").lower() for w in question.split()]
    keywords = [w for w in words if len(w) >= 3 and w not in stop_words][:10]

    if not keywords:
        docs = d1_query(
            "SELECT id, filename, category, content FROM documents ORDER BY uploaded_at DESC LIMIT 3"
        )
    else:
        predicates = " OR ".join(["LOWER(content) LIKE ?" for _ in keywords])
        params = [f"%{w}%" for w in keywords] + [limit]
        docs = d1_query(
            f"SELECT id, filename, category, content FROM documents WHERE {predicates} ORDER BY uploaded_at DESC LIMIT ?",
