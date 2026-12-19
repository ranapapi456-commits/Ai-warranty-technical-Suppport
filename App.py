import os
import json
import hashlib
import mimetypes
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
GROQ_MODEL = st.secrets.get("GROQ_MODEL", os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"))

# Cloudflare D1 is accessed through its REST API. Keep these values in
# Streamlit secrets / environment variables, never in source control.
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
st.markdown("""
<style>
.block-container {padding-top: 1.5rem; max-width: 1500px;}
[data-testid="stSidebar"] {background: #f5f7fb;}
.small-muted {color: #64748b; font-size: .85rem;}
</style>
""", unsafe_allow_html=True)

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
    # D1 REST responses return result sets; each contains rows.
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
        """CREATE INDEX IF NOT EXISTS idx_faulty_serial
           ON faulty_parts(serial_normalized)""",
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
# File extraction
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
    if name.endswith((".png", ".jpg", ".jpeg", ".tif", ".tiff")):
        image = Image.open(uploaded_file)
        return pytesseract.image_to_string(image)
    if name.endswith(".txt"):
        return raw.decode("utf-8", errors="replace")
    raise ValueError("Unsupported file. Use PDF, DOCX, XLSX, CSV, TXT, PNG, or JPG.")

def chunk_text(text: str, chunk_size: int = 1100, overlap: int = 150) -> list[str]:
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
        raise ValueError("No readable text was extracted. For scanned PDFs, add PDF OCR processing.")
    raw = uploaded_file.getvalue()
    sha = hashlib.sha256(raw).hexdigest()
    existing = d1_query("SELECT id, filename FROM documents WHERE sha256 = ?", [sha])
    if existing:
        return f"Duplicate file: already stored as {existing[0]['filename']}."
    doc_id = new_id("doc")
    d1_query(
        """INSERT INTO documents
        (id, filename, category, content, sha256, uploaded_at, uploaded_by, source_notes)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
        [doc_id, uploaded_file.name, category, content, sha, datetime.utcnow().isoformat(), "default", notes],
    )
    return f"Stored {uploaded_file.name} ({len(chunk_text(content))} text chunks prepared; document text saved in D1)."

# ---------------------------------------------------------------------
# Groq + internal-only retrieval
# ---------------------------------------------------------------------
def get_groq_client():
    if not GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY is missing. Add it to Streamlit secrets.")
    return Groq(api_key=GROQ_API_KEY)

def retrieve_internal_context(question: str, limit: int = 8) -> list[dict]:
    """Simple keyword retrieval baseline. Replace with Vectorize hybrid retrieval for scale."""
    words = [w.strip(".,?!:;()[]{}").lower() for w in question.split()]
    words = [w for w in words if len(w) >= 4][:8]
    if not words:
        return []
    # Parameterized LIKE predicates; this is lexical retrieval, not vector search.
    predicates = " OR ".join(["LOWER(content) LIKE ?" for _ in words])
    params = [f"%{w}%" for w in words]
    params.append(limit)
    return d1_query(
        f"""SELECT id, filename, category, content
            FROM documents WHERE {predicates}
            ORDER BY uploaded_at DESC LIMIT ?""",
        params,
    )

def retrieve_internal_context(question: str, limit: int = 10) -> list[dict]:
    """Retrieve matching documents and extract the most relevant text chunks."""
    stop_words = {"what", "when", "where", "which", "that", "this", "with", "from", "have", "does", "manual", "booklet"}
    words = [
        w.strip(".,?!:;()[]{}\"'").lower()
        for w in question.split()
    ]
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
            params,
        )

    scored_chunks = []
    for d in docs:
        chunks = chunk_text(d.get("content") or "", chunk_size=1500, overlap=250)
        for idx, chunk in enumerate(chunks):
            chunk_lower = chunk.lower()
            score = sum(chunk_lower.count(kw) for kw in keywords) if keywords else 1
            if score > 0 or not keywords:
                scored_chunks.append({
                    "score": score,
                    "id": d["id"],
                    "filename": d["filename"],
                    "category": d["category"],
                    "chunk_index": idx + 1,
                    "text": chunk,
                })

    scored_chunks.sort(key=lambda x: x["score"], reverse=True)
    return scored_chunks[:12]


def answer_from_internal_docs(question: str, history: list[dict]) -> tuple[str, list[dict]]:
    chunks = retrieve_internal_context(question)
    if not chunks:
        return (
            "I could not find matching keywords in the approved internal documents. "
            "Try using specific part names, error codes, or terms from the manual.",
            [],
        )

    context_parts = []
    seen_docs = {}
    for c in chunks:
        context_parts.append(
            f"[SOURCE: {c['filename']} | SECTION/CHUNK: {c['chunk_index']} | DOCUMENT ID: {c['id']}]\n{c['text']}"
        )
        seen_docs[c["id"]] = {
            "id": c["id"],
            "filename": c["filename"],
            "category": c["category"],
        }

    context = "\n\n---\n\n".join(context_parts)
    system = (
        "You are an internal maintenance technical support assistant. "
        "Answer using ONLY the supplied internal document excerpts. Do not use outside knowledge "
        "or invent specifications. Combine relevant details across excerpts clearly. "
        "If the excerpts do not contain the answer, state what is missing. "
        "Cite source filename and document ID for each claim. Do not make final warranty approvals."
    )

    messages = [{"role": "system", "content": system}]
    for item in history[-6:]:
        if item["role"] in ("user", "assistant"):
            messages.append({"role": item["role"], "content": item["content"]})

    messages.append({
        "role": "user",
        "content": f"QUESTION:\n{question}\n\nINTERNAL DOCUMENT EXCERPTS:\n{context}",
    })

    completion = get_groq_client().chat.completions.create(
        model=GROQ_MODEL,
        messages=messages,
        temperature=0.1,
    )
    return completion.choices[0].message.content, list(seen_docs.values())

# ---------------------------------------------------------------------
# Exact serial number duplicate detection
# ---------------------------------------------------------------------
def normalize_serial(value: Any) -> str:
    # Keep letters and digits; remove spaces and common separators.
    return "".join(ch for ch in str(value or "").upper() if ch.isalnum())

def find_serial(serial: str) -> list[dict]:
    normalized = normalize_serial(serial)
    if not normalized:
        return []
    return d1_query(
        """SELECT * FROM faulty_parts
           WHERE serial_normalized = ?
           ORDER BY fault_date ASC, created_at ASC""",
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
         dealership, fault_date, vehicle_vin, source_filename, source_notes,
         created_at, created_by)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        [new_id("part"), serial, normalized, part_number, description,
         dealership, fault_date, vin, source, "User-confirmed OCR/manual entry",
         datetime.utcnow().isoformat(), "default"],
    )
    return True, []

# ---------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------
st.title("🛠️ Maintenance Intelligence")
st.caption("Internal-document technical support • Dealership report review • Warranty checks • Faulty-part duplicate detection")

if not d1_ready():
    st.warning("Cloudflare D1 is not configured. Add the three D1 credentials in `.streamlit/secrets.toml` before using database features.")
else:
    with st.sidebar:
        st.success("Cloudflare D1 credentials detected")
        if st.button("Initialize / verify database", use_container_width=True):
            try:
                init_db()
                st.success("Database tables are ready.")
            except Exception as e:
                st.error(str(e))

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
    st.caption("Security mode: internal documents only. No web search is implemented.")

if page == "Dashboard":
    st.subheader("System overview")
    if d1_ready():
        try:
            docs = d1_query("SELECT COUNT(*) AS n FROM documents")
            parts = d1_query("SELECT COUNT(*) AS n FROM faulty_parts")
            runs = d1_query("SELECT COUNT(*) AS n FROM analysis_runs")
            c1, c2, c3 = st.columns(3)
            c1.metric("Stored documents", docs[0]["n"] if docs else 0)
            c2.metric("Faulty-part records", parts[0]["n"] if parts else 0)
            c3.metric("Analysis runs", runs[0]["n"] if runs else 0)
        except Exception as e:
            st.error(f"Database unavailable: {e}")
    st.info("Start by initializing the database, then upload your maintenance manuals and warranty booklets in Document Library.")
    st.markdown("""
    **Implementation note:** this starter version stores extracted document text in D1 and uses keyword retrieval.
    For production-scale Corrective RAG, add Cloudflare R2 for original files and Cloudflare Vectorize for embeddings.
    """)

elif page == "Document Library":
    st.subheader("Document Library")
    st.write("Upload approved maintenance manuals, warranty booklets, historical dealership reports, and service-coupon records.")
    with st.form("document_upload"):
        file = st.file_uploader("Choose a document", type=["pdf", "docx", "xlsx", "xls", "csv", "txt", "png", "jpg", "jpeg"])
        category = st.selectbox("Document category", [
            "Maintenance Manual", "Warranty Booklet", "Dealership Report",
            "Free-Service Coupon", "Other Approved Internal Document"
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
                with st.spinner("Extracting and storing..."):
                    init_db()
                    result = store_document(file, category, notes)
                st.success(result)
            except Exception as e:
                st.error(str(e))
    if d1_ready():
        try:
            rows = d1_query("SELECT id, filename, category, uploaded_at, source_notes FROM documents ORDER BY uploaded_at DESC LIMIT 100")
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        except Exception as e:
            st.error(str(e))

elif page == "AI Technical Support":
    st.subheader("Internal AI Technical Support")
    st.caption("Answers are generated only from retrieved documents stored in your Cloudflare D1 database.")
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
                init_db()
                with st.spinner("Searching internal documents and preparing an answer..."):
                    answer, sources = answer_from_internal_docs(prompt, st.session_state.chat_history[:-1])
                st.markdown(answer)
                if sources:
                    with st.expander("Retrieved internal sources"):
                        for source in sources:
                            st.write(f"**{source['filename']}** — {source['category']} — ID: `{source['id']}`")
                st.session_state.chat_history.append({"role": "assistant", "content": answer})
                if d1_ready():
                    session_id = st.session_state.get("session_id")
                    if not session_id:
                        session_id = new_id("session")
                        st.session_state.session_id = session_id
                    d1_query(
                        "INSERT INTO chat_messages (id, session_id, role, content, source_document_ids, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                        [new_id("msg"), session_id, "user", prompt, None, datetime.utcnow().isoformat()],
                    )
                    d1_query(
                        "INSERT INTO chat_messages (id, session_id, role, content, source_document_ids, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                        [new_id("msg"), session_id, "assistant", answer, json.dumps([d["id"] for d in sources]), datetime.utcnow().isoformat()],
                    )
            except Exception as e:
                st.error(str(e))
    if st.button("Clear current chat"):
        st.session_state.chat_history = []
        st.rerun()

elif page == "Dealership Excel Review":
    st.subheader("Dealership Excel Review")
    st.warning("This starter provides extraction and a preliminary AI-assisted review. Do not use its output as an automatic warranty approval.")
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
                else:
                    init_db()
                    internal_docs = d1_query(
                        """SELECT id, filename, category, content FROM documents
                           WHERE category IN ('Maintenance Manual', 'Warranty Booklet')
                           ORDER BY uploaded_at DESC LIMIT 20"""
                    )
                    if not internal_docs:
                        st.error("Upload the relevant maintenance manual and warranty booklet first.")
                    else:
                        context = "\n\n".join(
                            f"FILE: {d['filename']} [{d['category']}]\n{(d['content'] or '')[:5000]}"
                            for d in internal_docs
                        )
                        report_text = df.to_csv(index=False)[:18000]
                        prompt = (
                            "Review the dealership report only against the supplied internal documents. "
                            "Do not use outside knowledge. Identify evidence-backed maintenance procedure "
                            "deviations and warranty items requiring review. Do not invent missing facts. "
                            "If a condition cannot be verified, label it Unknown / Requires Review. "
                            "Return concise findings with source filenames and page references when available.\n\n"
                            f"INTERNAL DOCUMENTS:\n{context}\n\nDEALERSHIP REPORT:\n{report_text}"
                        )
                        with st.spinner("Analyzing report..."):
                            completion = get_groq_client().chat.completions.create(
                                model=GROQ_MODEL,
                                messages=[
                                    {"role": "system", "content": "You are a strict internal-document auditor. Use only supplied evidence."},
                                    {"role": "user", "content": prompt},
                                ],
                                temperature=0.0,
                            )
                            result_text = completion.choices[0].message.content
                        st.markdown(result_text)
                        result_obj = {"findings": result_text, "rows": len(df), "columns": list(df.columns)}
                        save_analysis(excel.name, "Dealership Excel Review", result_obj)
                        st.download_button(
                            "Download review as text",
                            data=result_text,
                            file_name="dealership_review.txt",
                            mime="text/plain",
                        )
        except Exception as e:
            st.error(f"Could not read/analyze file: {e}")

elif page == "Faulty Part Serial Check":
    st.subheader("Faulty Part Serial Number Verification")
    st.write("Upload a photo of the faulty part label. The app will scan the serial number and register it against a Vehicle VIN.")

    image_file = st.file_uploader("Upload faulty-part image", type=["png", "jpg", "jpeg"], key="fault_image")

    if image_file:
        st.image(image_file, caption="Uploaded image", use_container_width=True)

        # Scan image once and store result in session_state
        file_key = f"scan_{image_file.name}_{image_file.size}"
        if file_key not in st.session_state:
            with st.spinner("Scanning serial number from image..."):
                try:
                    st.session_state[file_key] = extract_serial_from_image(image_file)
                except Exception as e:
                    st.error(f"Could not scan image: {e}")
                    st.session_state[file_key] = None

        detected = st.session_state.get(file_key)

        if detected:
            serial = (detected.get("serial_number") or "").strip()
            part_number = (detected.get("part_number") or "").strip()
            detected_vin = (detected.get("vin") or "").strip()

            if not serial:
                st.error("No serial number could be detected in this photo. Please upload a clearer picture.")
            else:
                # Show scanned serial number (read-only)
                st.info(
                    f"**Detected Serial Number:** `{serial}`  \n"
                    f"**Part Number:** `{part_number or 'N/A'}`"
                )

                # Ask user to enter/confirm the VIN to register the serial number against
                vin_input = st.text_input(
                    "Enter Vehicle VIN (required to register this serial number)",
                    value=detected_vin,
                    placeholder="e.g., LHG12345678901234",
                )

                if st.button("Check & Register Serial Number Against VIN", type="primary"):
                    if not d1_ready():
                        st.error("Configure Cloudflare D1 first.")
                    elif not vin_input.strip():
                        st.error("Please enter the Vehicle VIN before registering the serial number.")
                    else:
                        try:
                            init_db()
                            clean_vin = vin_input.strip().upper()
                            matches = find_serial(serial)
                            if matches:
                                st.error(f"⚠️ DUPLICATE DETECTED — Serial `{serial}` is already registered.")
                                st.dataframe(pd.DataFrame(matches), use_container_width=True, hide_index=True)
                            else:
                                inserted, _ = save_faulty_part(
                                    serial,
                                    part_number,
                                    "Auto-scanned from image",
                                    "",
                                    date.today().isoformat(),
                                    clean_vin,
                                    image_file.name,
                                )
                                if inserted:
                                    st.success(
                                        f"✅ Serial number `{serial}` has been registered against VIN `{clean_vin}`."
                                    )
                                else:
                                    st.warning("Duplicate found during save; record was not added.")
                        except Exception as e:
                            st.error(str(e))

st.divider()
st.caption("Prototype foundation — validate all extracted data and business rules with your maintenance/warranty team before operational use.")
