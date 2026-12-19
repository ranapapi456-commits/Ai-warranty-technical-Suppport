from pathlib import Path
import zipfile, textwrap

out = Path("/mnt/data/maintenance_intelligence_improved")
(out / ".streamlit").mkdir(parents=True, exist_ok=True)

app = r'''import os
import json
import hashlib
from datetime import datetime, date
from typing import Any, Optional

import streamlit as st
import pandas as pd
import requests
from groq import Groq
from pypdf import PdfReader
from docx import Document as DocxDocument
from PIL import Image
import pytesseract
import fitz  # PyMuPDF: renders PDF pages for OCR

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
GROQ_MODEL = st.secrets.get("GROQ_MODEL", os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"))
CF_ACCOUNT_ID = st.secrets.get("CF_ACCOUNT_ID", os.getenv("CF_ACCOUNT_ID", ""))
CF_D1_DATABASE_ID = st.secrets.get("CF_D1_DATABASE_ID", os.getenv("CF_D1_DATABASE_ID", ""))
CF_API_TOKEN = st.secrets.get("CF_API_TOKEN", os.getenv("CF_API_TOKEN", ""))
D1_API_URL = (
    f"https://api.cloudflare.com/client/v4/accounts/{CF_ACCOUNT_ID}"
    f"/d1/database/{CF_D1_DATABASE_ID}/query"
)
MAX_FILE_MB = int(os.getenv("MAX_FILE_MB", "40"))
PDF_OCR_DPI = int(os.getenv("PDF_OCR_DPI", "250"))
MIN_PDF_TEXT_CHARS = int(os.getenv("MIN_PDF_TEXT_CHARS", "45"))
CHUNK_SIZE = 1800
CHUNK_OVERLAP = 250

st.markdown("""
<style>
.block-container {padding-top: 1.5rem; max-width: 1500px;}
[data-testid="stSidebar"] {background: #f5f7fb;}
.small-muted {color: #64748b; font-size: .85rem;}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------
# Cloudflare D1
# ---------------------------------------------------------------------
def d1_ready() -> bool:
    return bool(CF_ACCOUNT_ID and CF_D1_DATABASE_ID and CF_API_TOKEN)

def d1_query(sql: str, params: Optional[list] = None) -> list[dict]:
    if not d1_ready():
        raise RuntimeError("Cloudflare D1 is not configured. Add its three credentials in Streamlit Secrets.")
    headers = {"Authorization": f"Bearer {CF_API_TOKEN}", "Content-Type": "application/json"}
    response = requests.post(
        D1_API_URL, headers=headers, json={"sql": sql, "params": params or []}, timeout=60
    )
    response.raise_for_status()
    body = response.json()
    if not body.get("success"):
        raise RuntimeError(f"D1 query failed: {body.get('errors', body)}")
    results = body.get("result", [])
    return results[0].get("results", []) if results else []

def d1_insert_many(table: str, columns: list[str], rows: list[tuple], batch_size: int = 40):
    """Insert rows in bounded parameter batches to stay within D1 request limits."""
    if not rows:
        return
    col_sql = ", ".join(columns)
    width = len(columns)
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        one_row = "(" + ", ".join(["?"] * width) + ")"
        sql = f"INSERT INTO {table} ({col_sql}) VALUES " + ", ".join([one_row] * len(batch))
        params = [value for row in batch for value in row]
        d1_query(sql, params)

def init_db():
    statements = [
        """CREATE TABLE IF NOT EXISTS documents (
            id TEXT PRIMARY KEY, filename TEXT NOT NULL, category TEXT NOT NULL,
            content TEXT, sha256 TEXT NOT NULL, uploaded_at TEXT NOT NULL,
            uploaded_by TEXT, source_notes TEXT
        )""",
        """CREATE TABLE IF NOT EXISTS document_chunks (
            id TEXT PRIMARY KEY, document_id TEXT NOT NULL, filename TEXT NOT NULL,
            category TEXT NOT NULL, page_number INTEGER, chunk_index INTEGER NOT NULL,
            extraction_method TEXT, content TEXT NOT NULL, created_at TEXT NOT NULL
        )""",
        "CREATE INDEX IF NOT EXISTS idx_chunks_document ON document_chunks(document_id)",
        "CREATE INDEX IF NOT EXISTS idx_chunks_page ON document_chunks(document_id, page_number)",
        """CREATE TABLE IF NOT EXISTS faulty_parts (
            id TEXT PRIMARY KEY, serial_number TEXT NOT NULL, serial_normalized TEXT NOT NULL,
            part_number TEXT, part_description TEXT, dealership TEXT, fault_date TEXT,
            vehicle_vin TEXT, source_filename TEXT, source_notes TEXT,
            created_at TEXT NOT NULL, created_by TEXT
        )""",
        "CREATE INDEX IF NOT EXISTS idx_faulty_serial ON faulty_parts(serial_normalized)",
        """CREATE TABLE IF NOT EXISTS analysis_runs (
            id TEXT PRIMARY KEY, filename TEXT NOT NULL, analysis_type TEXT NOT NULL,
            result_json TEXT NOT NULL, created_at TEXT NOT NULL, created_by TEXT
        )""",
        """CREATE TABLE IF NOT EXISTS chat_messages (
            id TEXT PRIMARY KEY, session_id TEXT NOT NULL, role TEXT NOT NULL,
            content TEXT NOT NULL, source_document_ids TEXT, created_at TEXT NOT NULL
        )""",
    ]
    for sql in statements:
        d1_query(sql)

def new_id(prefix: str) -> str:
    return f"{prefix}_{hashlib.sha256(os.urandom(24)).hexdigest()[:18]}"

def save_analysis(filename: str, analysis_type: str, result: dict, user: str = "default"):
    d1_query(
        "INSERT INTO analysis_runs (id, filename, analysis_type, result_json, created_at, created_by) VALUES (?, ?, ?, ?, ?, ?)",
        [new_id("run"), filename, analysis_type, json.dumps(result, ensure_ascii=False),
         datetime.utcnow().isoformat(), user],
    )

# ---------------------------------------------------------------------
# Extraction: page-aware PDF text + OCR fallback
# ---------------------------------------------------------------------
def split_into_chunks(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    text = " ".join((text or "").split())
    if not text:
        return []
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        # Prefer a word boundary near the end, without creating tiny chunks.
        if end < len(text):
            boundary = text.rfind(" ", start + int(chunk_size * 0.7), end)
            if boundary > start:
                end = boundary
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return [c for c in chunks if c]

def extract_pdf_pages(raw: bytes) -> tuple[list[dict], dict]:
    pages = []
    report = {"total_pages": 0, "text_pages": 0, "ocr_pages": 0, "failed_pages": [], "warnings": []}
    reader = PdfReader(__import__("io").BytesIO(raw), strict=False)
    report["total_pages"] = len(reader.pages)
    pdf_doc = fitz.open(stream=raw, filetype="pdf")
    for index, page in enumerate(reader.pages):
        page_no = index + 1
        text = ""
        method = "pdf_text"
        try:
            text = page.extract_text(extraction_mode="layout") or page.extract_text() or ""
        except Exception as exc:
            report["warnings"].append(f"Page {page_no}: PDF text extraction error ({type(exc).__name__}).")
        if len(" ".join(text.split())) < MIN_PDF_TEXT_CHARS:
            method = "ocr"
            try:
                pix = pdf_doc.load_page(index).get_pixmap(
                    matrix=fitz.Matrix(PDF_OCR_DPI / 72, PDF_OCR_DPI / 72), alpha=False
                )
                image = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                text = pytesseract.image_to_string(image, config="--psm 6") or ""
                if len(" ".join(text.split())) < MIN_PDF_TEXT_CHARS:
                    method = "ocr_low_text"
                    report["failed_pages"].append(page_no)
                else:
                    report["ocr_pages"] += 1
            except Exception as exc:
                method = "ocr_failed"
                report["failed_pages"].append(page_no)
                report["warnings"].append(
                    f"Page {page_no}: OCR unavailable or failed ({type(exc).__name__})."
                )
        else:
            report["text_pages"] += 1
        pages.append({"page_number": page_no, "text": text.strip(), "method": method})
    pdf_doc.close()
    return pages, report

def extract_document(uploaded_file) -> tuple[list[dict], dict]:
    name = uploaded_file.name.lower()
    raw = uploaded_file.getvalue()
    if len(raw) > MAX_FILE_MB * 1024 * 1024:
        raise ValueError(f"File exceeds the {MAX_FILE_MB} MB limit.")
    if name.endswith(".pdf"):
        return extract_pdf_pages(raw)
    if name.endswith(".docx"):
        doc = DocxDocument(__import__("io").BytesIO(raw))
        pieces = [p.text for p in doc.paragraphs if p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                pieces.append(" | ".join(cell.text.strip() for cell in row.cells))
        return [{"page_number": None, "text": "\n".join(pieces), "method": "docx_text"}], {
            "total_pages": None, "text_pages": 1, "ocr_pages": 0, "failed_pages": [], "warnings": []
        }
    if name.endswith((".xlsx", ".xls", ".csv")):
        import io
        if name.endswith(".csv"):
            df = pd.read_csv(io.BytesIO(raw), dtype=str).fillna("")
        else:
            df = pd.read_excel(io.BytesIO(raw), dtype=str).fillna("")
        return [{"page_number": None, "text": "TABLE DATA:\n" + df.to_csv(index=False), "method": "table_text"}], {
            "total_pages": None, "text_pages": 1, "ocr_pages": 0, "failed_pages": [], "warnings": []
        }
    if name.endswith((".png", ".jpg", ".jpeg", ".tif", ".tiff")):
        text = pytesseract.image_to_string(Image.open(__import__("io").BytesIO(raw)))
        return [{"page_number": None, "text": text, "method": "image_ocr"}], {
            "total_pages": None, "text_pages": 0, "ocr_pages": 1, "failed_pages": [], "warnings": []
        }
    if name.endswith(".txt"):
        return [{"page_number": None, "text": raw.decode("utf-8", errors="replace"), "method": "text_file"}], {
            "total_pages": None, "text_pages": 1, "ocr_pages": 0, "failed_pages": [], "warnings": []
        }
    raise ValueError("Unsupported file. Use PDF, DOCX, XLSX, XLS, CSV, TXT, PNG, JPG, or TIFF.")

def store_document(uploaded_file, category: str, notes: str = "") -> tuple[str, dict]:
    raw = uploaded_file.getvalue()
    sha = hashlib.sha256(raw).hexdigest()
    existing = d1_query("SELECT id, filename FROM documents WHERE sha256 = ? LIMIT 1", [sha])
    if existing:
        return f"Duplicate file: already stored as {existing[0]['filename']}.", {}
    pages, report = extract_document(uploaded_file)
    usable_pages = [p for p in pages if (p.get("text") or "").strip()]
    if not usable_pages:
        raise ValueError(
            "No readable text was extracted. Check the PDF quality and confirm OCR is installed. "
            "The file was not stored."
        )
    doc_id = new_id("doc")
    uploaded_at = datetime.utcnow().isoformat()
    full_text = "\n\n".join(
        (f"[PDF PAGE {p['page_number']}]\n" if p["page_number"] else "") + p["text"]
        for p in usable_pages
    )
    # Keep legacy content field bounded. Full searchable content is stored as page-aware chunks.
    legacy_content = full_text[:90000]
    d1_query(
        """INSERT INTO documents
        (id, filename, category, content, sha256, uploaded_at, uploaded_by, source_notes)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
        [doc_id, uploaded_file.name, category, legacy_content, sha, uploaded_at, "default", notes],
    )
    chunk_rows = []
    total_chunks = 0
    for page in usable_pages:
        for idx, chunk in enumerate(split_into_chunks(page["text"])):
            chunk_rows.append((
                new_id("chk"), doc_id, uploaded_file.name, category,
                page["page_number"], idx, page["method"], chunk, uploaded_at
            ))
            total_chunks += 1
    d1_insert_many(
        "document_chunks",
        ["id", "document_id", "filename", "category", "page_number",
         "chunk_index", "extraction_method", "content", "created_at"],
        chunk_rows,
    )
    report["stored_chunks"] = total_chunks
    report["usable_pages"] = len(usable_pages)
    report["empty_pages"] = report["total_pages"] - len(usable_pages) if report["total_pages"] is not None else 0
    report["document_id"] = doc_id
    return f"Stored {uploaded_file.name}: {len(usable_pages)} readable page(s), {total_chunks} searchable chunks.", report

# ---------------------------------------------------------------------
# Retrieval: keyword-ranked page chunks, with optional document filter
# ---------------------------------------------------------------------
STOP_WORDS = {
    "what", "when", "where", "which", "with", "from", "that", "this", "your",
    "have", "does", "should", "could", "would", "please", "explain", "according",
    "manual", "vehicle", "using", "about", "into", "then", "than", "there",
}

def query_terms(question: str) -> list[str]:
    import re
    terms = [w.lower() for w in re.findall(r"[A-Za-z0-9][A-Za-z0-9_-]{2,}", question)]
    return list(dict.fromkeys(w for w in terms if w not in STOP_WORDS))[:18]

def retrieve_internal_context(question: str, limit: int = 10, document_id: Optional[str] = None) -> list[dict]:
    terms = query_terms(question)
    if not terms:
        return []
    # Search all stored chunks for any query term; rank in Python by term coverage/frequency.
    predicates = " OR ".join(["LOWER(c.content) LIKE ?" for _ in terms])
    params = [f"%{term}%" for term in terms]
    filter_sql = ""
    if document_id:
        filter_sql = " AND c.document_id = ?"
        params.append(document_id)
    rows = d1_query(
        f"""SELECT c.id, c.document_id, c.filename, c.category, c.page_number,
                   c.extraction_method, c.content
            FROM document_chunks c
            WHERE ({predicates}) {filter_sql}
            LIMIT 500""",
        params,
    )
    ranked = []
    for row in rows:
        body = (row.get("content") or "").lower()
        coverage = sum(1 for term in terms if term in body)
        frequency = sum(body.count(term) for term in terms)
        phrase_bonus = 4 if question.strip().lower() in body else 0
        row["_score"] = coverage * 5 + min(frequency, 20) + phrase_bonus
        ranked.append(row)
    ranked.sort(key=lambda x: (x["_score"], x.get("page_number") or 0), reverse=True)
    # Prefer diverse pages but allow multiple chunks from one page if relevant.
    return ranked[:limit]

def answer_from_internal_docs(question: str, history: list[dict], document_id: Optional[str] = None):
    chunks = retrieve_internal_context(question, limit=12, document_id=document_id)
    if not chunks:
        return (
            "I could not find supporting text in the indexed internal documents. "
            "I will not use outside information or guess. Check the extraction report and upload/reprocess the correct manual if needed.",
            [],
        )
    context_parts = []
    total_chars = 0
    for c in chunks:
        source = (
            f"[SOURCE: {c['filename']} | CATEGORY: {c['category']} | "
            f"PDF PAGE: {c.get('page_number') or 'not applicable'} | "
            f"DOCUMENT ID: {c['document_id']} | CHUNK: {c['id']}]\n{c['content']}"
        )
        if total_chars + len(source) > 22000:
            continue
        context_parts.append(source)
        total_chars += len(source)
    context = "\n\n---\n\n".join(context_parts)
    system = (
        "You are an internal maintenance technical support assistant. Use ONLY the supplied excerpts. "
        "Never use outside knowledge, internet information, assumptions, or invented specifications. "
        "Answer the exact question. Do not claim a procedure is absent merely because one excerpt is incomplete. "
        "If supplied evidence is insufficient, state exactly what is missing. "
        "Cite every material claim with the exact source filename and PDF page number shown in the source label. "
        "Distinguish PDF page numbers from printed manual page numbers if the source does not establish both. "
        "Do not make final warranty approvals."
    )
    messages = [{"role": "system", "content": system}]
    for item in history[-6:]:
        if item.get("role") in ("user", "assistant"):
            messages.append({"role": item["role"], "content": item["content"]})
    messages.append({
        "role": "user",
        "content": f"QUESTION:\n{question}\n\nRETRIEVED INTERNAL PAGE CHUNKS:\n{context}",
    })
    completion = Groq(api_key=GROQ_API_KEY).chat.completions.create(
        model=GROQ_MODEL, messages=messages, temperature=0.1
    )
    return completion.choices[0].message.content, chunks

# ---------------------------------------------------------------------
# Faulty part serial helpers
# ---------------------------------------------------------------------
def normalize_serial(value: Any) -> str:
    return "".join(ch for ch in str(value or "").upper() if ch.isalnum())

def find_serial(serial: str) -> list[dict]:
    normalized = normalize_serial(serial)
    if not normalized:
        return []
    return d1_query(
        "SELECT * FROM faulty_parts WHERE serial_normalized = ? ORDER BY fault_date ASC, created_at ASC",
        [normalized],
    )

def save_faulty_part(serial: str, part_number: str, description: str,
                     dealership: str, fault_date: str, vin: str, source: str):
    normalized = normalize_serial(serial)
    if not normalized:
        raise ValueError("Serial number is empty after normalization.")
    matches = find_serial(serial)
    if matches:
        return False, matches
    d1_query(
        """INSERT INTO faulty_parts
        (id, serial_number, serial_normalized, part_number, part_description,
         dealership, fault_date, vehicle_vin, source_filename, source_notes, created_at, created_by)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        [new_id("part"), serial, normalized, part_number, description, dealership,
         fault_date, vin, source, "User-confirmed OCR/manual entry",
         datetime.utcnow().isoformat(), "default"],
    )
    return True, []

# ---------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------
st.title("🛠️ Maintenance Intelligence")
st.caption("Internal-document technical support • Page-aware PDF extraction • Dealership review • Faulty-part duplicate detection")

if not d1_ready():
    st.warning("Cloudflare D1 is not configured. Add CF_ACCOUNT_ID, CF_D1_DATABASE_ID and CF_API_TOKEN in Streamlit Secrets.")
else:
    with st.sidebar:
        st.success("Cloudflare D1 credentials detected")
        if st.button("Initialize / upgrade database", use_container_width=True):
            try:
                init_db()
                st.success("Database tables are ready. Existing records are preserved.")
            except Exception as exc:
                st.error(str(exc))

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

with st.sidebar:
    st.header("Navigation")
    page = st.radio(
        "Choose a module",
        ["Dashboard", "Document Library", "AI Technical Support",
         "Dealership Excel Review", "Faulty Part Serial Check"],
        label_visibility="collapsed",
    )
    st.divider()
    st.caption("Security mode: internal documents only. No web search is used.")

if page == "Dashboard":
    st.subheader("System overview")
    if d1_ready():
        try:
            init_db()
            docs = d1_query("SELECT COUNT(*) AS n FROM documents")
            chunks = d1_query("SELECT COUNT(*) AS n FROM document_chunks")
            parts = d1_query("SELECT COUNT(*) AS n FROM faulty_parts")
            runs = d1_query("SELECT COUNT(*) AS n FROM analysis_runs")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Stored documents", docs[0]["n"] if docs else 0)
            c2.metric("Searchable chunks", chunks[0]["n"] if chunks else 0)
            c3.metric("Faulty-part records", parts[0]["n"] if parts else 0)
            c4.metric("Analysis runs", runs[0]["n"] if runs else 0)
        except Exception as exc:
            st.error(f"Database unavailable: {exc}")
    st.info("Upload manuals and warranty booklets in Document Library. For PDFs, the app extracts each page separately and attempts OCR on pages with little extractable text.")
    st.markdown(
        "**Important:** This version uses page-aware keyword retrieval, not vector embeddings. "
        "OCR completeness depends on scan quality and the OCR engine. Review each extraction report."
    )

elif page == "Document Library":
    st.subheader("Document Library")
    st.write("Upload approved manuals, warranty booklets, dealership reports and service-coupon records.")
    with st.form("document_upload"):
        file = st.file_uploader(
            "Choose a document",
            type=["pdf", "docx", "xlsx", "xls", "csv", "txt", "png", "jpg", "jpeg", "tif", "tiff"],
        )
        category = st.selectbox("Document category", [
            "Maintenance Manual", "Warranty Booklet", "Dealership Report",
            "Free-Service Coupon", "Other Approved Internal Document",
        ])
        notes = st.text_input("Notes (optional)")
        submitted = st.form_submit_button("Extract and store document", type="primary")
    if submitted:
        if not file:
            st.error("Choose a file first.")
        elif not d1_ready():
            st.error("Configure Cloudflare D1 first.")
        else:
            try:
                with st.spinner("Extracting every page, applying OCR where needed, and indexing text..."):
                    init_db()
                    message, report = store_document(file, category, notes)
                st.success(message)
                if report:
                    a, b, c, d = st.columns(4)
                    a.metric("PDF pages", report.get("total_pages") if report.get("total_pages") is not None else "N/A")
                    b.metric("Text-extracted pages", report.get("text_pages", 0))
                    c.metric("OCR pages", report.get("ocr_pages", 0))
                    d.metric("Searchable chunks", report.get("stored_chunks", 0))
                    st.write(f"Readable pages: {report.get('usable_pages', 0)} • Empty pages: {report.get('empty_pages', 0)}")
                    if report.get("failed_pages"):
                        st.error(f"Pages needing attention: {report['failed_pages']}")
                    if report.get("warnings"):
                        with st.expander("Extraction warnings"):
                            for warning in report["warnings"]:
                                st.warning(warning)
                    st.info("Keep the original PDF. If a page is listed as failed or empty, inspect it and consider uploading a clearer scan.")
            except Exception as exc:
                st.error(f"Could not process document: {exc}")
    if d1_ready():
        try:
            init_db()
            rows = d1_query(
                """SELECT d.id, d.filename, d.category, d.uploaded_at,
                          COUNT(c.id) AS searchable_chunks
                   FROM documents d LEFT JOIN document_chunks c ON c.document_id = d.id
                   GROUP BY d.id ORDER BY d.uploaded_at DESC LIMIT 100"""
            )
            st.subheader("Stored documents")
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
            if rows:
                selected = st.selectbox(
                    "Inspect extracted text for a document",
                    options=rows,
                    format_func=lambda x: f"{x['filename']} ({x['searchable_chunks']} chunks)",
                    key="inspect_doc",
                )
                if selected:
                    page_rows = d1_query(
                        """SELECT page_number, extraction_method, chunk_index, content
                           FROM document_chunks WHERE document_id = ?
                           ORDER BY page_number, chunk_index LIMIT 200""",
                        [selected["id"]],
                    )
                    with st.expander("View indexed page text", expanded=False):
                        st.dataframe(pd.DataFrame(page_rows), use_container_width=True, hide_index=True)
        except Exception as exc:
            st.error(f"Could not load document library: {exc}")

elif page == "AI Technical Support":
    st.subheader("Internal AI Technical Support")
    st.caption("Answers are grounded only in page-aware chunks retrieved from Cloudflare D1.")
    selected_doc_id = None
    if d1_ready():
        try:
            init_db()
            doc_rows = d1_query("SELECT id, filename, category FROM documents ORDER BY uploaded_at DESC")
            options = [{"id": "", "filename": "Search all documents", "category": ""}] + doc_rows
            selected = st.selectbox(
                "Search scope",
                options=options,
                format_func=lambda x: x["filename"],
            )
            selected_doc_id = selected["id"] or None
        except Exception as exc:
            st.warning(f"Could not load document filters: {exc}")
    for item in st.session_state.chat_history:
        with st.chat_message(item["role"]):
            st.markdown(item["content"])
    prompt = st.chat_input("Ask a maintenance or technical question...")
    if prompt:
        st.session_state.chat_history.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            try:
                if not d1_ready():
                    raise RuntimeError("Configure Cloudflare D1 first.")
                if not GROQ_API_KEY:
                    raise RuntimeError("GROQ_API_KEY is missing from Streamlit Secrets.")
                init_db()
                with st.spinner("Searching relevant pages and preparing an evidence-based answer..."):
                    answer, sources = answer_from_internal_docs(
                        prompt, st.session_state.chat_history[:-1], selected_doc_id
                    )
                st.markdown(answer)
                if sources:
                    with st.expander("Retrieved evidence (manual pages and chunks)"):
                        for source in sources:
                            page_label = f"PDF page {source['page_number']}" if source.get("page_number") else "Page not applicable"
                            st.write(
                                f"**{source['filename']}** — {page_label} — "
                                f"{source['category']} — {source['extraction_method']} — score {source['_score']}"
                            )
                            st.caption(source["content"])
                st.session_state.chat_history.append({"role": "assistant", "content": answer})
                session_id = st.session_state.get("session_id") or new_id("session")
                st.session_state.session_id = session_id
                d1_query(
                    "INSERT INTO chat_messages (id, session_id, role, content, source_document_ids, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                    [new_id("msg"), session_id, "user", prompt, None, datetime.utcnow().isoformat()],
                )
                d1_query(
                    "INSERT INTO chat_messages (id, session_id, role, content, source_document_ids, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                    [new_id("msg"), session_id, "assistant", answer,
                     json.dumps(list(dict.fromkeys(s["document_id"] for s in sources))),
                     datetime.utcnow().isoformat()],
                )
            except Exception as exc:
                st.error(str(exc))
    if st.button("Clear current chat"):
        st.session_state.chat_history = []
        st.rerun()

elif page == "Dealership Excel Review":
    st.subheader("Dealership Excel Review")
    st.warning("This is an evidence-assisted review, not an automatic warranty approval.")
    excel = st.file_uploader("Upload dealership report", type=["xlsx", "xls", "csv"], key="excel_upload")
    if excel:
        try:
            if excel.name.lower().endswith(".csv"):
                df = pd.read_csv(excel, dtype=str).fillna("")
            else:
                df = pd.read_excel(excel, dtype=str).fillna("")
            st.write("Preview")
            st.dataframe(df.head(100), use_container_width=True)
            if st.button("Analyze report", type="primary"):
                if not d1_ready():
                    st.error("Configure Cloudflare D1 first.")
                elif not GROQ_API_KEY:
                    st.error("Configure GROQ_API_KEY first.")
                else:
                    init_db()
                    docs = d1_query(
                        """SELECT id, filename, category, content FROM documents
                           WHERE category IN ('Maintenance Manual', 'Warranty Booklet')
                           ORDER BY uploaded_at DESC LIMIT 20"""
                    )
                    if not docs:
                        st.error("Upload the relevant maintenance manual and warranty booklet first.")
                    else:
                        context = "\n\n".join(
                            f"FILE: {d['filename']} [{d['category']}]\n{(d['content'] or '')[:3500]}"
                            for d in docs
                        )
                        report_text = df.to_csv(index=False)[:18000]
                        prompt_text = (
                            "Review the dealership report only against supplied internal documents. "
                            "Identify evidence-backed procedure deviations and warranty items requiring review. "
                            "Do not invent facts. Mark unverifiable conditions Unknown / Requires Review. "
                            "Cite source filename and page only where explicitly present in supplied text.\n\n"
                            f"INTERNAL DOCUMENTS:\n{context}\n\nDEALERSHIP REPORT:\n{report_text}"
                        )
                        with st.spinner("Analyzing report..."):
                            completion = Groq(api_key=GROQ_API_KEY).chat.completions.create(
                                model=GROQ_MODEL,
                                messages=[
                                    {"role": "system", "content": "You are a strict internal-document auditor. Use only supplied evidence."},
                                    {"role": "user", "content": prompt_text},
                                ],
                                temperature=0.0,
                            )
                        result_text = completion.choices[0].message.content
                        st.markdown(result_text)
                        save_analysis(
                            excel.name, "Dealership Excel Review",
                            {"findings": result_text, "rows": len(df), "columns": list(df.columns)},
                        )
                        st.download_button(
                            "Download review as text", data=result_text,
                            file_name="dealership_review.txt", mime="text/plain",
                        )
        except Exception as exc:
            st.error(f"Could not read/analyze file: {exc}")

elif page == "Faulty Part Serial Check":
    st.subheader("Faulty Part Serial Number Verification")
    st.write("Upload a photo or enter the serial number manually. Check OCR text before saving.")
    image_file = st.file_uploader("Upload faulty-part log image", type=["png", "jpg", "jpeg"], key="fault_image")
    if image_file:
        st.image(image_file, caption="Uploaded image", use_container_width=True)
        try:
            extracted = pytesseract.image_to_string(Image.open(image_file))
            st.text_area("OCR text (review)", value=extracted, height=120)
        except Exception as exc:
            st.warning(f"OCR could not run: {exc}. Enter the serial number manually.")
    with st.form("serial_form"):
        serial = st.text_input("Serial number")
        part_number = st.text_input("Part number (optional)")
        description = st.text_input("Part description (optional)")
        dealership = st.text_input("Dealership (optional)")
        fault_date = st.date_input("Fault/report date", value=date.today())
        vin = st.text_input("Vehicle VIN (optional)")
        source = image_file.name if image_file else "Manual entry"
        confirm_unique = st.checkbox("I have checked the serial number and confirm it is correct and may be saved if unique.")
        check = st.form_submit_button("Check serial number and save if confirmed", type="primary")
    if check:
        if not d1_ready():
            st.error("Configure Cloudflare D1 first.")
        elif not serial.strip():
            st.error("Enter the serial number exactly as shown on the record.")
        else:
            try:
                init_db()
                matches = find_serial(serial)
                if matches:
                    st.error("Previously recorded serial number — possible duplicate.")
                    st.dataframe(pd.DataFrame(matches), use_container_width=True, hide_index=True)
                    st.info("No new historical record was inserted.")
                else:
                    st.success("No exact normalized serial-number match found.")
                    if confirm_unique:
                        inserted, _ = save_faulty_part(
                            serial, part_number, description, dealership,
                            fault_date.isoformat(), vin, source,
                        )
                        if inserted:
                            st.success("New faulty-part record saved.")
                        else:
                            st.warning("A duplicate was found during the save check; no new record was inserted.")
                    else:
                        st.info("No record was saved. Tick the confirmation box and submit again.")
            except Exception as exc:
                st.error(str(exc))

st.divider()
st.caption(
    "Improved prototype. Validate extraction reports and all maintenance/warranty decisions with qualified staff. "
    "OCR cannot guarantee perfect recognition of poor scans, handwriting, diagrams or tables."
)
'''
(out / "app.py").write_text(app, encoding="utf-8")
(out / "requirements.txt").write_text(
"""streamlit>=1.36
pandas>=2.2
requests>=2.31
groq>=0.9
pypdf>=5.0
PyMuPDF>=1.24
python-docx>=1.1
Pillow>=10.0
pytesseract>=0.3.10
openpyxl>=3.1
xlrd>=2.0
""", encoding="utf-8")
(out / "packages.txt").write_text("tesseract-ocr\n", encoding="utf-8")
(out / "README.txt").write_text("""MAINTENANCE INTELLIGENCE — IMPROVED VERSION

Files:
- app.py: replacement Streamlit application
- requirements.txt: Python dependencies
- packages.txt: installs the Tesseract OCR system package on Streamlit Community Cloud

IMPORTANT DATABASE NOTES:
1. This app keeps the existing D1 tables and adds document_chunks. It creates the new table/indexes when you click "Initialize / upgrade database".
2. Existing document rows and faulty-part records are preserved.
3. Previously uploaded PDFs were NOT stored as original files by the old app. They cannot be re-OCRed from D1. After deploying this update, upload the original PDF again in Document Library. The app will detect the same file hash only if it exists as a previously stored document; if it reports duplicate, the old record must be removed/replaced or you can use a new copy of the PDF. Do not delete database records without a backup.
4. OCR attempts pages where extracted text is below the configured threshold. The extraction report lists pages with low/failed OCR. It cannot guarantee perfect recognition of low-quality scans, handwriting, diagrams, or complex tables.
5. Search is improved page-aware keyword retrieval, not Vectorize embeddings yet. It searches chunks throughout the document and cites PDF page numbers.

DEPLOY:
1. Back up your GitHub repository and Cloudflare D1 database first.
2. Replace your repository app.py with this app.py.
3. Replace requirements.txt with the supplied requirements.txt.
4. Add packages.txt to the repository root.
5. Commit and push to GitHub; Streamlit Cloud should redeploy.
6. In the app, click "Initialize / upgrade database".
7. Upload the original SX5GEV User Manual PDF again under Document Library.
8. Check the extraction report. Review failed/empty pages.
9. In AI Technical Support, choose that manual in Search scope and ask a question about household AC charging.

SECRETS:
Keep the existing Streamlit Secrets:
GROQ_API_KEY, GROQ_MODEL, CF_ACCOUNT_ID, CF_D1_DATABASE_ID, CF_API_TOKEN.
Never put secrets in GitHub or share them in chat.

This is a prototype; keep a backup and validate extracted technical instructions against the source manual.
""", encoding="utf-8")

zip_path = Path("/mnt/data/maintenance_intelligence_improved.zip")
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
    for f in out.iterdir():
        z.write(f, arcname=f.name)

print(f"Created {zip_path} ({zip_path.stat().st_size:,} bytes)")
print(f"app.py lines: {len(app.splitlines())}")
