# Module 04 Project Report
## RAG, Embeddings & Vector Databases

### Project Title
Chat With Your Documents — A Document-Based Question Answering System

### Objective
To build a Retrieval-Augmented Generation (RAG) application that answers user questions using information retrieved from uploaded documents.

### Technologies Used
- Python
- Streamlit
- Google Gemini API
- Gemini Embedding model (`gemini-embedding-001`)
- Gemini language model (`gemini-3.5-flash-lite`)
- ChromaDB
- PyPDF
- python-docx

### Implementation
1. Users upload PDF, DOCX, or TXT documents.
2. Text is extracted from each document.
3. Extracted text is divided into overlapping chunks.
4. Gemini creates embeddings for the chunks.
5. ChromaDB stores the embeddings, text chunks, and source metadata.
6. A user question is converted into an embedding.
7. ChromaDB retrieves the most semantically similar chunks.
8. Retrieved context is sent to Gemini to generate a grounded answer.
9. Source filenames and chunk references are displayed with the answer.

### Key Concepts
- **RAG:** Combines information retrieval with language generation.
- **Embeddings:** Dense numerical vectors that represent semantic meaning.
- **Chunking:** Splits long documents into smaller, searchable passages.
- **Vector database:** Stores embeddings and retrieves similar vectors.
- **Semantic similarity:** Finds passages based on meaning rather than exact keyword matching.
- **Hallucination reduction:** The prompt instructs the model to answer only from retrieved context and admit when information is missing.

### Expected Output
A user can upload documents, ask questions about their contents, and receive answers supported by retrieved document passages.

### Limitations
- Scanned PDFs require OCR.
- The demo uses an in-memory ChromaDB client; uploaded documents must be processed again after an app restart.
- Gemini API access, rate limits, and costs depend on the user's Google AI Studio project.

### Conclusion
The project demonstrates an end-to-end RAG workflow: document processing, text chunking, embedding generation, vector storage, semantic retrieval, and LLM-based answer generation.
