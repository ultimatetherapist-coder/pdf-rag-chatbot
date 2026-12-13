# PDF Chatbot using RAG

A Python-based Retrieval-Augmented Generation (RAG) application for answering questions from PDF documents using semantic search and Google Gemini.

## Features

- PDF text extraction and overlapping text chunking.
- Semantic embeddings using Sentence Transformers.
- Persistent vector storage using ChromaDB.
- Semantic similarity-based document retrieval.
- Relevance threshold for filtering unrelated questions.
- Context-based answer generation using Google Gemini.
- Separate ingestion and question-answering pipelines.
- Modular and reusable architecture.

## Technologies

- Python 3.12
- PyPDF
- Sentence Transformers (all-MiniLM-L6-v2)
- ChromaDB
- Google Gemini API
- Python-dotenv

## Project Structure

```
rag_project/
├── rag/
│   ├── __init__.py
│   ├── config.py
│   ├── chunking.py
│   ├── embeddings.py
│   ├── vector_store.py
│   ├── retriever.py
│   └── generator.py
├── experiments/
├── ingest.py
├── query.py
├── sample.pdf
├── requirements.txt
├── .gitignore
└── README.md
```

The `experiments/` directory contains earlier learning scripts and RAG prototypes.

## Installation

Clone the repository:

```bash
git clone https://github.com/ultimatetherapist-coder/pdf-rag-chatbot.git
cd pdf-rag-chatbot
```

Create a virtual environment:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_api_key_here
```

## Usage

### 1. Document Ingestion

```bash
python ingest.py
```

Extracts PDF text, creates chunks, generates embeddings and stores them in ChromaDB.

### 2. Question Answering

```bash
python query.py
```

Retrieves relevant document chunks and generates an answer using Google Gemini.

Ingestion only needs to be performed initially or when the source document changes.

## Current Limitations

- Single-PDF support.
- Fixed-size word-based chunking.
- Experimental relevance threshold.
- No automated evaluation framework yet.

## Future Improvements

- Exception handling and logging.
- Unit and integration testing.
- Retrieval and generation evaluation.
- Relevance threshold optimization.
- Document reranking.
- Multi-PDF support and source citations.
- FastAPI integration.
- Interactive user interface.
- GitHub Actions for automated testing.

## Project Status

Under active development.