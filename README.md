# Chat With Your Documents — Module 04

A Retrieval-Augmented Generation (RAG) application built with Streamlit, Gemini API, Gemini text embeddings, and ChromaDB.

## Features
- Upload PDF, DOCX, and TXT documents
- Extract text and split it into overlapping chunks
- Create semantic embeddings using `gemini-embedding-001`
- Store vectors and metadata in ChromaDB
- Retrieve relevant chunks using semantic similarity
- Generate document-grounded answers using `gemini-3.5-flash-lite`
- Display source filenames and chunk references
- Adjustable retrieval count and answer temperature
- Hallucination control: the assistant says when the answer is not in the uploaded documents

## Setup

1. Install Python 3.10+.
2. Create a virtual environment (recommended).
3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Set the Gemini API key as an environment variable:

   **Windows PowerShell**
   ```powershell
   $env:GEMINI_API_KEY="YOUR_API_KEY"
   ```

   **macOS/Linux**
   ```bash
   export GEMINI_API_KEY="YOUR_API_KEY"
   ```

5. Run the application:

   ```bash
   streamlit run app.py
   ```

## Streamlit Community Cloud deployment

- Push `app.py`, `requirements.txt`, `README.md`, and `PROJECT_REPORT.md` to a GitHub repository.
- Deploy the repository on Streamlit Community Cloud with `app.py` as the main file.
- In **Manage app → Settings → Secrets**, add:

  ```toml
  GEMINI_API_KEY = "YOUR_API_KEY"
  ```

- Save and reboot the app.

## How the RAG pipeline works

1. **Document ingestion:** PDF, DOCX, and TXT files are read.
2. **Chunking:** text is divided into overlapping word chunks.
3. **Embedding:** Gemini converts each chunk into a dense vector.
4. **Vector storage:** ChromaDB stores vectors, text, and source metadata.
5. **Retrieval:** the user's question is embedded and ChromaDB finds the most similar chunks.
6. **Generation:** retrieved context is passed to Gemini, which answers only from that context.

## Notes
- Scanned/image-only PDFs need OCR before text can be extracted.
- ChromaDB uses an in-memory client in this demo. Re-upload documents after a Streamlit app restart.
- API usage may incur costs or be subject to free-tier limits. Avoid uploading confidential documents.
- Never commit API keys to GitHub.
