from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import streamlit as st

from src.hr_assistant import HRAssistant
from src.config import AppConfig
from src.document_loader import load_document
from src.models import CandidateDocument


st.set_page_config(
    page_title="Multi-Agent HR Assistant",
    page_icon="HR",
    layout="wide",
)


def save_upload(uploaded_file, directory: Path) -> Path:
    file_path = directory / uploaded_file.name
    file_path.write_bytes(uploaded_file.getbuffer())
    return file_path


def display_value(value, fallback: str = "Unknown") -> str:
    if value is None:
        return fallback
    if isinstance(value, str):
        return value or fallback
    if isinstance(value, list):
        if not value:
            return fallback
        return f"{len(value)} entries"
    return str(value)


def display_score(score) -> str:
    if isinstance(score, float) and score.is_integer():
        score = int(score)
    return f"{score}/10"


def render_candidate_card(candidate: CandidateDocument) -> None:
    with st.container(border=True):
        st.subheader(candidate.name)
        st.caption(candidate.file_name)
        cols = st.columns(3)
        # Match Score (default Streamlit metric)
        cols[0].metric("Match Score", display_score(candidate.score))
        # Experience (smaller font)
        with cols[1]:
            st.markdown(f"""
<div style="font-size:12px; color:gray;">Experience</div>
<div style="font-size:15px; font-weight:500;">
{display_value(candidate.experience)}
</div>
""", unsafe_allow_html=True,)
            # Seniority (smaller font)
        with cols[2]:
                st.markdown(f"""
<div style="font-size:12px; color:gray;">Seniority</div>
<div style="font-size:15px; font-weight:500;">
{display_value(candidate.seniority)}
</div>
""",
        unsafe_allow_html=True,
    )

        if candidate.summary:
            st.write(candidate.summary)

        if candidate.skills:
            st.markdown("**Skills**")
            st.write(", ".join(candidate.skills))

        if candidate.strengths:
            st.markdown("**Strengths**")
            st.write(", ".join(candidate.strengths))

        if candidate.risks:
            st.markdown("**Risks / gaps**")
            st.write(", ".join(candidate.risks))

        if candidate.questions:
            st.markdown("**Interview questions**")
            for question in candidate.questions:
                st.write(f"- {question}")


def main() -> None:
    st.title("Multi-Agent HR Assistant")

    with st.sidebar:
        st.header("Model Settings")
        llm_model = st.text_input("LLM", value="llama3.2:latest")
        embedding_model = st.text_input("Embeddings", value="all-minilm:22m")
        chunk_size = st.slider("Chunk size", 400, 1800, 900, 100)
        top_k = st.slider("Resume sections to retrieve", 2, 8, 4)

    job_file = st.file_uploader(
        "Upload job description",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=False,
    )
    resume_files = st.file_uploader(
        "Upload resumes",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True,
    )

    can_run = job_file is not None and bool(resume_files)
    run_clicked = st.button("Analyze Candidates", type="primary", disabled=not can_run)

    if not run_clicked:
        return

    config = AppConfig(
        llm_model=llm_model,
        embedding_model=embedding_model,
        chunk_size=chunk_size,
        retrieval_k=top_k,
    )

    with TemporaryDirectory() as tmp_dir_name:
        tmp_dir = Path(tmp_dir_name)
        job_path = save_upload(job_file, tmp_dir)
        resume_paths = [save_upload(file, tmp_dir) for file in resume_files]

        with st.status("Reading documents", expanded=True) as status:
            job_description = load_document(job_path)
            resumes = [
                CandidateDocument(
                    file_name=path.name,
                    raw_text=load_document(path),
                )
                for path in resume_paths
            ]
            status.update(label="Running agents", state="running")

            assistant = HRAssistant(config)
            results, recommendation = assistant.analyze(job_description, resumes)
            status.update(label="Analysis complete", state="complete")

    ranked = sorted(results, key=lambda candidate: candidate.score, reverse=True)

    st.header("Final Recommendation")
    st.success(recommendation)

    st.header("Candidate Ranking")
    for candidate in ranked:
        render_candidate_card(candidate)


if __name__ == "__main__":
    main()
