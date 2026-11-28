# Hallucination-Aware RAG with Evidence Verification

A starter implementation for the project described in the submitted abstract.

## Features
- Upload text-based PDF documents.
- Extract PDF text and split it into chunks.
- Generate semantic embeddings with Sentence Transformers.
- Store/search vectors using FAISS.
- Generate grounded answers with Gemini through LangChain.
- Ask Gemini to assess individual claims as supported, contradicted, or insufficiently supported.
- Regenerate an answer when claims are contradicted or insufficiently supported.
- Display retrieved source filenames and verification results.

## Requirements
- Python 3.10 or 3.11 recommended.
- Internet connection for installing packages, downloading the embedding model, and calling Gemini.
- A Gemini API key.

## Setup (Windows PowerShell)
Open a terminal in the project folder and run:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

Open `.env` and replace `YOUR_GEMINI_API_KEY` with your own key. Do not share or upload `.env` to GitHub.

## Run the project
Open **two terminals** in the project folder. Activate the virtual environment in both.

Terminal 1 - Flask backend:
```powershell
python backend/app.py
```

Terminal 2 - Streamlit frontend:
```powershell
streamlit run frontend/streamlit_app.py
```

Open the local Streamlit address shown in the terminal (usually http://localhost:8501).

## Dataset
The `data/sample_documents/renewable_energy_basics.txt` file is a small sample knowledge document. To test the PDF upload feature, save/print this content as a PDF, then upload that PDF in the application. The CSV in `data/evaluation_questions.csv` contains starter test questions and expected evidence topics.

For a stronger evaluation dataset, collect a set of reliable PDFs in one selected domain (for example, education or renewable energy), then create questions with reference answers and source-page references.

## Important limitations
- This is a working academic prototype/starter, not a production-grade fact checker.
- The verifier is an LLM-assisted judgement and can itself make mistakes. It does not mathematically prove that a claim is true.
- Contradiction detection depends on whether the retrieved passages contain enough evidence.
- Scanned/image-only PDFs need OCR; this version extracts selectable text only.
- The current FAISS index is in memory and resets when the Flask server restarts.
- Uploaded PDFs are processed in memory; they are not permanently stored.
- Do not use this prototype for medical, legal, or other high-stakes decisions.
