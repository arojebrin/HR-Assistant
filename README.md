# Multi-Agent HR Assistant

An AI-powered hiring assistant that parses resumes, ranks candidates against a job description, generates technical interview questions, and recommends the strongest candidates.

## Stack

- LLM: `llama3.2:latest` through Ollama
- Embeddings: `all-minilm:22m` through Ollama
- Vector database: ChromaDB
- Framework: LangChain
- UI: Streamlit
- Language: Python

## Prerequisites

1. Install and start Ollama.
2. Pull the required models:

```powershell
ollama pull llama3.2:latest
ollama pull all-minilm:22m
```

3. Install Python dependencies:

```powershell
pip install -r requirements.txt
```

## Run

```powershell
streamlit run app.py
```

Upload one job description file and multiple resumes. The app will:

1. Extract text from PDF, DOCX, or TXT files.
2. Structure candidate information with the resume parsing agent.
3. Chunk and embed resumes in ChromaDB.
4. Rank candidates against the job description.
5. Generate technical questions per candidate.
6. Compare candidates and produce a final recommendation.

## Project Structure

```text
app.py
  src/
    question_agent.py
    rag_agent.py
    ranking_agent.py
    recommendation_agent.py
    resume_parser_agent.py

  hr_assistant.py
  config.py
  document_loader.py
  models.py
  vector_store.py
```
