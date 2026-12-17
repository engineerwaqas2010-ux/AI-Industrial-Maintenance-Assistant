"""
AI Industrial Maintenance Assistant
Two-file, free-tier-friendly Streamlit application.

Core RAG pipeline:
PDF manuals -> PyPDF extraction -> overlapping text chunks -> TF-IDF vectors
-> cosine-similarity retrieval -> Groq LLM answer with source/page references.

Run locally:
    pip install -r requirements.txt
    streamlit run app.py

Set GROQ_API_KEY in the environment or Streamlit Community Cloud Secrets.
"""

from __future__ import annotations

import io
import os
import re
from datetime import date, datetime
from typing import Any

import streamlit as st
from groq import Groq
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ---------------------------------------------------------------------------
# Page configuration and styling
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="AI Industrial Maintenance Assistant",
    page_icon="🛠️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .main {background-color: #f7f9fc;}
      .block-container {padding-top: 1.5rem; padding-bottom: 2rem;}
      .hero {
        padding: 1.35rem 1.5rem; border-radius: 14px;
        background: linear-gradient(110deg, #102a43, #176b87);
        color: white; margin-bottom: 1rem;
      }
      .hero h1 {color: white; margin-bottom: .25rem;}
      .hero p {color: #e6f4f7; margin-bottom: 0;}
      .small-note {color: #52606d; font-size: .9rem;}
      div[data-testid="stMetric"] {
        background: white; border: 1px solid #e5eaf0;
        padding: 12px; border-radius: 10px;
      }
      .safety {
        background: #fff7e6; border-left: 5px solid #e0a126;
        padding: 12px 15px; border-radius: 6px; color: #493610;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Constants and session state
# ---------------------------------------------------------------------------

EQUIPMENT_TYPES = [
    "CNC Lathe Machine",
    "Dynamic Balancing Machine",
    "Overhead Crane",
    "Forklift",
    "Industrial Compressor",
    "Other",
]

DEFAULT_MODEL = "llama-3.3-70b-versatile"
MAX_FILE_MB = 25
MAX_TOTAL_MB = 75
DEFAULT_CHUNK_SIZE = 900
DEFAULT_CHUNK_OVERLAP = 150

for key, default in {
    "chunks": [],
    "vectorizer": None,
    "matrix": None,
    "processed_files": [],
    "manual_count": 0,
    "last_retrieval": [],
}.items():
    if key not in st.session_state:
        st.session_state[key] = default


# ---------------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------------

def get_secret(name: str, default: str = "") -> str:
    """Read a secret from Streamlit Secrets first, then environment variables."""
    try:
        value = st.secrets.get(name, "")
        if value:
            return str(value).strip()
    except Exception:
        # Streamlit Secrets may not be configured in a local/Colab environment.
        pass
    return os.getenv(name, default).strip()


def split_into_chunks(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[str]:
    """Split text into overlapping character chunks, preferably at word boundaries."""
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []

    chunk_size = max(300, int(chunk_size))
    overlap = max(0, min(int(overlap), chunk_size // 2))
    chunks: list[str] = []
    start = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            # Avoid cutting a word in half.
            boundary = text.rfind(" ", start + chunk_size // 2, end)
            if boundary > start:
                end = boundary

        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= len(text):
            break
        start = max(start + 1, end - overlap)

    return chunks


def extract_pdf_pages(uploaded_file: Any) -> tuple[list[dict[str, Any]], str | None]:
    """Extract text page-by-page, preserving human-readable 1-based page numbers."""
    try:
        file_bytes = uploaded_file.getvalue()
        reader = PdfReader(io.BytesIO(file_bytes))

        if reader.is_encrypted:
            try:
                result = reader.decrypt("")
                if result == 0:
                    return [], "This PDF is password-protected and could not be opened."
            except Exception:
                return [], "This PDF is password-protected and could not be opened."

        extracted: list[dict[str, Any]] = []
        for page_number, page in enumerate(reader.pages, start=1):
            page_text = (page.extract_text() or "").strip()
            if page_text:
                extracted.append(
                    {
                        "source": uploaded_file.name,
                        "page": page_number,
                        "text": page_text,
                    }
                )

        if not extracted:
            return [], (
                "No selectable text was found. The PDF may be scanned/image-only; "
                "OCR is not included in this lightweight version."
            )
        return extracted, None

    except Exception as exc:
        return [], f"Could not read this PDF: {exc}"


def build_chunks(
    uploaded_files: list[Any],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> tuple[list[dict[str, Any]], list[str], list[str]]:
    """Extract all PDFs and create chunks that retain source and page metadata."""
    all_chunks: list[dict[str, Any]] = []
    successful_files: list[str] = []
    errors: list[str] = []

    for uploaded_file in uploaded_files:
        pages, error = extract_pdf_pages(uploaded_file)
        if error:
            errors.append(f"{uploaded_file.name}: {error}")
            continue

        file_chunk_count = 0
        for page in pages:
            page_chunks = split_into_chunks(page["text"], chunk_size, overlap)
            for chunk_index, chunk_text in enumerate(page_chunks, start=1):
                all_chunks.append(
                    {
                        "source": page["source"],
                        "page": page["page"],
                        "chunk": chunk_index,
                        "text": chunk_text,
                    }
                )
                file_chunk_count += 1

        if file_chunk_count:
            successful_files.append(uploaded_file.name)
        else:
            errors.append(f"{uploaded_file.name}: no usable text chunks were created.")

    return all_chunks, successful_files, errors


def build_tfidf_index(chunks: list[dict[str, Any]]) -> tuple[Any, Any]:
    """Build a TF-IDF matrix from all document chunks."""
    texts = [item["text"] for item in chunks]
    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),
        max_features=50000,
        sublinear_tf=True,
    )
    matrix = vectorizer.fit_transform(texts)
    return vectorizer, matrix


def retrieve_chunks(question: str, top_k: int = 5) -> list[dict[str, Any]]:
    """Retrieve the most relevant chunks using cosine similarity."""
    if not question.strip() or not st.session_state.chunks:
        return []

    vectorizer = st.session_state.vectorizer
    matrix = st.session_state.matrix
    if vectorizer is None or matrix is None:
        return []

    try:
        query_vector = vectorizer.transform([question])
        scores = cosine_similarity(query_vector, matrix).flatten()
        ranked_indices = scores.argsort()[::-1][:top_k]

        results: list[dict[str, Any]] = []
        for index in ranked_indices:
            score = float(scores[index])
            if score <= 0:
                continue
            item = dict(st.session_state.chunks[int(index)])
            item["score"] = score
            results.append(item)
        return results
    except Exception:
        return []


def get_groq_client() -> tuple[Groq | None, str | None]:
    api_key = get_secret("GROQ_API_KEY")
    if not api_key:
        return None, (
            "Groq API key not found. Add GROQ_API_KEY to Streamlit Secrets "
            "or set it as an environment variable."
        )
    try:
        return Groq(api_key=api_key), None
    except Exception as exc:
        return None, f"Could not initialize the Groq client: {exc}"


def call_groq(system_prompt: str, user_prompt: str) -> str:
    """Call Groq using a configurable model name."""
    client, error = get_groq_client()
    if error or client is None:
        raise RuntimeError(error or "Groq client is unavailable.")

    model_name = get_secret("GROQ_MODEL", DEFAULT_MODEL)
    try:
        response = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.2,
            max_tokens=1800,
        )
        answer = response.choices[0].message.content
        return answer.strip() if answer else "The AI model returned an empty response."
    except Exception as exc:
        message = str(exc)
        if "rate_limit" in message.lower() or "429" in message:
            raise RuntimeError(
                "The Groq free-tier rate limit may have been reached. "
                "Please wait and try again, or check your Groq account limits."
            ) from exc
        raise RuntimeError(
            f"Groq request failed. Check the API key, model availability, "
            f"network connection, and account limits. Details: {message}"
        ) from exc


def format_sources(results: list[dict[str, Any]]) -> str:
    """Format retrieved chunks for the LLM prompt."""
    blocks = []
    for number, item in enumerate(results, start=1):
        blocks.append(
            f"[Source {number}: {item['source']}, PDF page {item['page']}, "
            f"retrieval score {item['score']:.3f}]\n{item['text']}"
        )
    return "\n\n".join(blocks)


def render_source_list(results: list[dict[str, Any]]) -> None:
    if not results:
        st.info("No relevant passages were retrieved from the indexed manuals.")
        return

    st.markdown("#### Retrieved manual references")
    for number, item in enumerate(results, start=1):
        with st.expander(
            f"{number}. {item['source']} — page {item['page']} "
            f"(similarity: {item['score']:.3f})"
        ):
            st.write(item["text"])


def safety_notice() -> None:
    st.markdown(
        """
        <div class="safety">
        <strong>Safety notice:</strong> AI-generated content is decision-support
        information only. Follow approved OEM manuals, site procedures, lockout/tagout
        requirements, applicable regulations, and authorized engineering judgment.
        Never use this application as the sole basis for operating, lifting, balancing,
        repairing, or returning equipment to service.
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Sidebar navigation and API status
# ---------------------------------------------------------------------------

with st.sidebar:
    st.title("🛠️ Maintenance AI")
    page = st.radio(
        "Navigation",
        [
            "Home Dashboard",
            "Technical Manual Assistant",
            "AI Troubleshooting",
            "Maintenance Checklist",
            "Maintenance Report",
            "About Project",
        ],
    )
    st.divider()
    st.caption("Supported equipment")
    for equipment in EQUIPMENT_TYPES[:-1]:
        st.write(f"• {equipment}")
    st.divider()
    if get_secret("GROQ_API_KEY"):
        st.success("Groq API key detected")
    else:
        st.warning("Groq API key not configured")
    st.caption("Free-tier compatible design")


# ---------------------------------------------------------------------------
# Home dashboard
# ---------------------------------------------------------------------------

st.markdown(
    """
    <div class="hero">
      <h1>AI Industrial Maintenance Assistant</h1>
      <p>Document-grounded technical support for industrial maintenance teams</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if page == "Home Dashboard":
    st.subheader("Welcome")
    st.write(
        "Upload equipment manuals, retrieve relevant technical information, "
        "investigate reported symptoms, and prepare maintenance documentation."
    )

    col1, col2, col3 = st.columns(3)
    col1.metric("Indexed manuals", len(st.session_state.processed_files))
    col2.metric("Indexed text chunks", len(st.session_state.chunks))
    col3.metric("RAG method", "TF-IDF")

    st.markdown("### What this assistant can do")
    feature_cols = st.columns(2)
    with feature_cols[0]:
        st.markdown("**📚 Technical Manual Assistant**")
        st.write("Search uploaded PDF manuals and ask questions in natural language.")
        st.markdown("**🔍 AI Troubleshooting**")
        st.write("Structure a fault investigation and retrieve related manual passages.")
        st.markdown("**📋 Maintenance Checklists**")
        st.write("Create editable, downloadable inspection checklists.")
    with feature_cols[1]:
        st.markdown("**📝 Maintenance Reports**")
        st.write("Prepare consistent maintenance reports from technician inputs.")
        st.markdown("**📌 Source traceability**")
        st.write("Show retrieved document names, page numbers, and similarity scores.")
        st.markdown("**☁️ Free-tier deployment**")
        st.write("Designed for Colab, GitHub, Groq free-tier access, and Streamlit Community Cloud.")

    st.info(
        "Start by opening Technical Manual Assistant, uploading one or more PDF "
        "manuals, and selecting **Process manuals**."
    )
    safety_notice()


# ---------------------------------------------------------------------------
# Technical Manual Assistant (RAG)
# ---------------------------------------------------------------------------

elif page == "Technical Manual Assistant":
    st.subheader("📚 RAG Technical Manual Assistant")
    st.write(
        "Upload PDF manuals. The app extracts page text, creates overlapping chunks, "
        "indexes them with TF-IDF, and retrieves passages using cosine similarity."
    )

    uploaded_files = st.file_uploader(
        "Upload one or more PDF maintenance manuals",
        type=["pdf"],
        accept_multiple_files=True,
        help=f"Maximum {MAX_FILE_MB} MB per PDF and {MAX_TOTAL_MB} MB total per upload.",
    )

    chunk_col1, chunk_col2, chunk_col3 = st.columns([1, 1, 1])
    with chunk_col1:
        chunk_size = st.number_input(
            "Chunk size (characters)", min_value=400, max_value=1800,
            value=DEFAULT_CHUNK_SIZE, step=100
        )
    with chunk_col2:
        chunk_overlap = st.number_input(
            "Chunk overlap", min_value=0, max_value=500,
            value=DEFAULT_CHUNK_OVERLAP, step=25
        )
    with chunk_col3:
        top_k = st.selectbox("Passages to retrieve", [3, 5, 7, 10], index=1)

    process_clicked = st.button(
        "⚙️ Process manuals", type="primary",
        disabled=not bool(uploaded_files),
    )

    if process_clicked and uploaded_files:
        file_sizes = [len(file.getvalue()) for file in uploaded_files]
        total_size_mb = sum(file_sizes) / (1024 * 1024)
        oversized = [
            file.name for file, size in zip(uploaded_files, file_sizes)
            if size > MAX_FILE_MB * 1024 * 1024
        ]

        if oversized:
            st.error(
                f"These files exceed the {MAX_FILE_MB} MB per-file limit: "
                + ", ".join(oversized)
            )
        elif total_size_mb > MAX_TOTAL_MB:
            st.error(f"Combined upload exceeds the {MAX_TOTAL_MB} MB limit.")
        else:
            with st.spinner("Extracting PDFs and building the TF-IDF index..."):
                chunks, successful, errors = build_chunks(
                    uploaded_files, int(chunk_size), int(chunk_overlap)
                )
                if chunks:
                    try:
                        vectorizer, matrix = build_tfidf_index(chunks)
                        st.session_state.chunks = chunks
                        st.session_state.vectorizer = vectorizer
                        st.session_state.matrix = matrix
                        st.session_state.processed_files = successful
                        st.session_state.manual_count = len(successful)
                        st.session_state.last_retrieval = []
                        st.success(
                            f"Processed {len(successful)} manual(s) and created "
                            f"{len(chunks)} searchable text chunk(s)."
                        )
                    except ValueError as exc:
                        st.error(f"Could not build the search index: {exc}")
                else:
                    st.error("No searchable text was extracted from the uploaded PDFs.")

                for error in errors:
                    st.warning(error)

    if st.session_state.chunks:
        st.success(
            f"Ready: {len(st.session_state.processed_files)} manual(s), "
            f"{len(st.session_state.chunks)} chunks indexed."
        )
        with st.expander("Currently indexed manuals"):
            for filename in st.session_state.processed_files:
                st.write(f"• {filename}")

        question = st.text_area(
            "Ask a question about your uploaded manuals",
            placeholder=(
                "Example: What inspection checks does the manual specify "
                "before operating the overhead crane?"
            ),
            height=100,
            key="manual_question",
        )

        ask_clicked = st.button("Ask the manuals", type="primary")
        if ask_clicked:
            if not question.strip():
                st.warning("Please enter a question.")
            else:
                with st.spinner("Retrieving manual passages and generating an answer..."):
                    results = retrieve_chunks(question, int(top_k))
                    st.session_state.last_retrieval = results

                    if not results:
                        st.warning(
                            "No sufficiently relevant text passages were retrieved. "
                            "Try different wording or check that the correct manual is indexed."
                        )
                    else:
                        context = format_sources(results)
                        system_prompt = (
                            "You are an industrial maintenance technical assistant. "
                            "Answer using the supplied manual excerpts as the primary "
                            "source. Do not invent specifications, torque values, "
                            "clearances, tolerances, capacities, frequencies, or procedures. "
                            "If the excerpts do not support an answer, say that the uploaded "
                            "manual excerpts do not provide enough information. Clearly "
                            "separate what the manual states from general suggestions. "
                            "Do not instruct users to bypass guards, interlocks, alarms, "
                            "load limits, or safety procedures. Mention that authorized "
                            "personnel must verify safety-critical work against the full OEM "
                            "manual and site procedures. Cite source labels and PDF pages "
                            "exactly as supplied."
                        )
                        user_prompt = (
                            f"TECHNICAL QUESTION:\n{question}\n\n"
                            f"RETRIEVED MANUAL EXCERPTS:\n{context}\n\n"
                            "Provide a clear answer with headings where useful. "
                            "Cite each supported point using the source filename and "
                            "PDF page number. If evidence is insufficient, say so explicitly."
                        )
                        try:
                            answer = call_groq(system_prompt, user_prompt)
                            st.markdown("### AI answer")
                            st.markdown(answer)
                            render_source_list(results)
                        except RuntimeError as exc:
                            st.error(str(exc))

        if st.session_state.last_retrieval:
            with st.expander("View latest retrieved passages"):
                render_source_list(st.session_state.last_retrieval)

        if st.button("Clear indexed manuals"):
            st.session_state.chunks = []
            st.session_state.vectorizer = None
            st.session_state.matrix = None
            st.session_state.processed_files = []
            st.session_state.manual_count = 0
            st.session_state.last_retrieval = []
            st.rerun()
    else:
        st.info("No manuals indexed yet. Upload PDF files and select Process manuals.")

    safety_notice()


# ---------------------------------------------------------------------------
# AI Troubleshooting Assistant
# ---------------------------------------------------------------------------

elif page == "AI Troubleshooting":
    st.subheader("🔍 AI Troubleshooting Assistant")
    st.write(
        "Describe the equipment fault. If manuals have been indexed, the assistant "
        "will retrieve relevant passages and use them as supporting context."
    )

    with st.form("troubleshooting_form"):
        equipment = st.selectbox("Equipment type", EQUIPMENT_TYPES)
        model = st.text_input("Equipment make / model (if known)")
        symptoms = st.text_area(
            "Observed symptoms",
            placeholder="Describe the abnormal condition, noise, vibration, leakage, alarm, etc.",
            height=120,
        )
        operating_conditions = st.text_area(
            "Operating conditions",
            placeholder="Load, speed, temperature, pressure, duty cycle, or recent changes (if known).",
            height=80,
        )
        fault_code = st.text_input("Fault / alarm code (optional)")
        troubleshoot_submit = st.form_submit_button("Analyze problem", type="primary")

    if troubleshoot_submit:
        if not symptoms.strip():
            st.warning("Please describe the observed symptoms.")
        else:
            query = (
                f"{equipment} {model} symptoms: {symptoms} "
                f"operating conditions: {operating_conditions} fault code: {fault_code}"
            )
            results = retrieve_chunks(query, 5)
            context = format_sources(results) if results else (
                "No relevant passages were retrieved from uploaded manuals."
            )
            system_prompt = (
                "You are a cautious industrial maintenance troubleshooting assistant. "
                "Provide a structured preliminary diagnostic aid, not a definitive diagnosis. "
                "Use retrieved manual excerpts as the evidence for manual-specific statements. "
                "Do not invent model-specific values or procedures. Separate: (1) information "
                "supported by uploaded manuals, (2) possible causes to investigate, and "
                "(3) general diagnostic suggestions. Do not recommend operating unsafe equipment, "
                "defeating safety devices, or performing work without isolation and qualified "
                "personnel. For cranes and forklifts, emphasize rated capacity, load stability, "
                "inspection, and authorized operators. For rotating machinery, emphasize guarding "
                "and isolation before inspection. Cite source filenames and PDF pages."
            )
            user_prompt = (
                f"Equipment: {equipment}\nMake/model: {model or 'Not provided'}\n"
                f"Symptoms: {symptoms}\nOperating conditions: "
                f"{operating_conditions or 'Not provided'}\n"
                f"Fault code: {fault_code or 'Not provided'}\n\n"
                f"Retrieved manual excerpts:\n{context}\n\n"
                "Prepare: problem summary, possible causes, safe diagnostic checks, "
                "potential corrective actions (subject to verification), tools/PPE, "
                "and manual references. State clearly if manual evidence is unavailable."
            )
            with st.spinner("Preparing a preliminary troubleshooting analysis..."):
                try:
                    answer = call_groq(system_prompt, user_prompt)
                    st.markdown("### Troubleshooting analysis")
                    st.markdown(answer)
                    render_source_list(results)
                except RuntimeError as exc:
                    st.error(str(exc))

    safety_notice()


# ---------------------------------------------------------------------------
# Maintenance Checklist Generator
# ---------------------------------------------------------------------------

elif page == "Maintenance Checklist":
    st.subheader("📋 Maintenance Checklist Generator")
    st.write(
        "Generate a practical draft checklist. Confirm task intervals, acceptance "
        "criteria, limits, and procedures using the relevant OEM documentation."
    )

    with st.form("checklist_form"):
        checklist_equipment = st.selectbox(
            "Equipment", EQUIPMENT_TYPES, key="checklist_equipment"
        )
        maintenance_type = st.selectbox(
            "Maintenance type",
            ["Pre-start inspection", "Routine preventive maintenance",
             "Periodic inspection", "Corrective maintenance follow-up", "Post-maintenance checks"],
        )
        checklist_model = st.text_input("Equipment make / model (optional)")
        checklist_scope = st.text_area(
            "Additional scope or known requirements (optional)",
            placeholder="Example: monthly inspection, abnormal vibration, recent component replacement.",
        )
        checklist_submit = st.form_submit_button("Generate checklist", type="primary")

    if checklist_submit:
        checklist_query = (
            f"{checklist_equipment} {maintenance_type} inspection maintenance "
            f"{checklist_scope}"
        )
        results = retrieve_chunks(checklist_query, 5)
        context = format_sources(results) if results else (
            "No relevant uploaded manual passages were retrieved."
        )
        system_prompt = (
            "You are an industrial maintenance checklist drafting assistant. "
            "Create a clear checklist with columns or numbered items for task, "
            "what to inspect, and record/result. Use manual excerpts where available. "
            "Never invent OEM limits, torque values, lubrication grades, inspection "
            "intervals, or acceptance criteria. Mark any item not specified in the "
            "provided excerpts as 'Verify against OEM/site procedure'. Include safe "
            "isolation, competent personnel, and required PPE considerations. "
            "This is a draft for review, not an approved maintenance procedure."
        )
        user_prompt = (
            f"Equipment: {checklist_equipment}\nModel: {checklist_model or 'Not provided'}\n"
            f"Maintenance type: {maintenance_type}\nScope: {checklist_scope or 'General'}\n\n"
            f"Manual excerpts:\n{context}\n\n"
            "Generate a well-organized checklist suitable for technician review. "
            "Include visual, mechanical, lubrication, alignment, vibration, temperature, "
            "fastener, housekeeping, and safety checks only where relevant to the equipment. "
            "Clearly mark checks that require OEM confirmation."
        )
        with st.spinner("Generating maintenance checklist..."):
            try:
                checklist_text = call_groq(system_prompt, user_prompt)
                st.markdown("### Draft maintenance checklist")
                st.markdown(checklist_text)
                st.download_button(
                    "⬇️ Download checklist (TXT)",
                    data=checklist_text.encode("utf-8"),
                    file_name=f"{checklist_equipment.lower().replace(' ', '_')}_checklist.txt",
                    mime="text/plain",
                )
                render_source_list(results)
            except RuntimeError as exc:
                st.error(str(exc))

    safety_notice()


# ---------------------------------------------------------------------------
# Maintenance Report Generator
# ---------------------------------------------------------------------------

elif page == "Maintenance Report":
    st.subheader("📝 Maintenance Report Generator")
    st.write("Enter the available job information to prepare a draft maintenance report.")

    with st.form("report_form"):
        report_equipment = st.selectbox(
            "Equipment", EQUIPMENT_TYPES, key="report_equipment"
        )
        report_tag = st.text_input("Equipment tag / ID")
        report_model = st.text_input("Make / model")
        report_date = st.date_input("Maintenance date", value=date.today())
        reported_problem = st.text_area("Reported problem", height=75)
        findings = st.text_area("Inspection findings", height=100)
        root_cause = st.text_area("Root cause (leave blank if not established)", height=65)
        corrective_action = st.text_area("Corrective actions performed / proposed", height=90)
        final_condition = st.selectbox(
            "Final equipment condition",
            ["Not yet assessed", "Under investigation", "Repair in progress",
             "Ready for authorized inspection", "Returned to service after authorization",
             "Out of service"],
        )
        report_submit = st.form_submit_button("Generate maintenance report", type="primary")

    if report_submit:
        if not reported_problem.strip() and not findings.strip():
            st.warning("Enter at least the reported problem or inspection findings.")
        else:
            report = f"""INDUSTRIAL MAINTENANCE REPORT
========================================
Equipment: {report_equipment}
Equipment tag / ID: {report_tag or 'Not provided'}
Make / model: {report_model or 'Not provided'}
Maintenance date: {report_date.strftime('%d %B %Y')}
Report generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}

1. REPORTED PROBLEM
{reported_problem or 'Not provided'}

2. INSPECTION FINDINGS
{findings or 'Not provided'}

3. ROOT CAUSE
{root_cause or 'Not established / not provided'}

4. CORRECTIVE ACTIONS
{corrective_action or 'Not provided'}

5. FINAL EQUIPMENT CONDITION
{final_condition}

6. REVIEW AND AUTHORIZATION
Prepared as a draft using user-provided information.
Inspection evidence, measurements, attachments, and approvals must be
verified and completed by authorized personnel before this report is finalized.

SAFETY AND TECHNICAL DISCLAIMER
This report does not replace approved OEM procedures, site requirements,
statutory inspections, or authorized engineering approval.
"""
            st.markdown("### Draft maintenance report")
            st.text(report)
            st.download_button(
                "⬇️ Download maintenance report (TXT)",
                data=report.encode("utf-8"),
                file_name=f"maintenance_report_{report_date.isoformat()}.txt",
                mime="text/plain",
            )

    safety_notice()


# ---------------------------------------------------------------------------
# About project
# ---------------------------------------------------------------------------

elif page == "About Project":
    st.subheader("ℹ️ About the Project")
    st.markdown(
        """
        **AI Industrial Maintenance Assistant** is a prototype decision-support
        application designed to help industrial maintenance teams access information
        in equipment manuals and prepare structured maintenance documentation.

        **Initial equipment scope**
        - CNC lathe machines
        - Dynamic balancing machines
        - Overhead cranes
        - Forklifts
        - Industrial compressors

        **Technology and workflow**
        - Streamlit provides the web interface.
        - PyPDF extracts text and page numbers from uploaded manuals.
        - TF-IDF represents document chunks as weighted word vectors.
        - Cosine similarity ranks passages relevant to a user's question.
        - Groq provides the language model used to formulate answers from retrieved context.

        **Important limitation:** TF-IDF is lexical retrieval, not deep semantic search.
        It may miss relevant passages when a question uses different terminology from
        the manual. Scanned PDFs without selectable text are not processed because OCR
        is not included in this lightweight version.
        """
    )
    st.markdown("### RAG workflow")
    st.code(
        "PDF manuals\n"
        "   ↓\n"
        "PyPDF text extraction (retain page numbers)\n"
        "   ↓\n"
        "Text chunking\n"
        "   ↓\n"
        "TF-IDF indexing\n"
        "   ↓\n"
        "Cosine-similarity retrieval\n"
        "   ↓\n"
        "Relevant passages + user question\n"
        "   ↓\n"
        "Groq LLM answer with source/page references",
        language="text",
    )
    safety_notice()


# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------

st.divider()
st.caption(
    "AI Industrial Maintenance Assistant | Prototype for technical decision support | "
    "Always verify safety-critical work against approved OEM and site procedures."
)
