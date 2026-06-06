# Insurance Document Q&A Agent

A multi-document RAG (Retrieval-Augmented Generation) agent that answers natural language questions across insurance policy PDFs. Built with the Anthropic Claude API, LangChain, and ChromaDB.

## Demo

Ask questions like:

- "How do I file a claim?"
- "What is the deductible for collision coverage?"
- "What does comprehensive coverage include?"
- "What is not covered under either policy?"

The agent retrieves relevant chunks from all ingested documents simultaneously and generates grounded, source-cited answers.

## Architecture

    PDF Documents
         |
         v
    Text Extraction (PyPDF)
         |
         v
    Semantic Chunking (LangChain RecursiveCharacterTextSplitter)
         |
         v
    Vector Embeddings (all-MiniLM-L6-v2 via ChromaDB)
         |
         v
    ChromaDB Vector Store (persistent, cosine similarity)
         |
         v
    Query Retrieval (top-K chunks across all documents)
         |
         v
    Claude Haiku (grounded answer generation with source citation)
         |
         v
    Streamlit Web UI

## Features

- Multi-document support: ingest any number of PDFs and query across all of them simultaneously
- Source citation: every answer identifies which document it came from
- Persistent vector store: ingested documents survive across sessions
- Clean web UI: built with Streamlit with conversation history
- CLI agent: terminal based interface for quick querying

## Tech Stack

- Anthropic Claude API (claude-haiku-4-5) for answer generation
- ChromaDB for local persistent vector storage with cosine similarity search
- LangChain Text Splitters for semantic chunking
- all-MiniLM-L6-v2 for local sentence embeddings
- PyPDF for PDF text extraction
- Streamlit for the web interface
- Python-dotenv for environment management

## Getting Started

### Prerequisites

- Python 3.10 or higher
- Anthropic API key (get one at console.anthropic.com)

### Installation

Clone the repository:

    git clone https://github.com/NabeelFaridi/insurance-doc-qa-agent.git
    cd insurance-doc-qa-agent

Create and activate a virtual environment:

    python -m venv venv
    venv\Scripts\activate

Install dependencies:

    pip install anthropic chromadb pypdf langchain-text-splitters python-dotenv streamlit sentence-transformers

Create a .env file in the project root and add your key:

    ANTHROPIC_API_KEY=your_api_key_here

### Usage

Ingest a PDF document:

    py ingest.py data/your_document.pdf

Ingest all PDFs in a folder:

    py ingest.py --folder data/

List all ingested documents:

    py ingest.py --list

Run the web UI:

    streamlit run app.py

Run the CLI agent:

    py agent.py

## Project Structure

    insurance-doc-qa-agent/
    ├── data/                  Sample insurance policy PDFs
    ├── chroma_db/             Local vector database (git-ignored)
    ├── ingest.py              PDF ingestion and chunking pipeline
    ├── agent.py               CLI question answering agent
    ├── app.py                 Streamlit web UI
    ├── .env                   API keys (git-ignored)
    └── README.md

## Key Engineering Decisions

**Why RAG over fine-tuning?**
Insurance policy documents change frequently and contain factual information that must be cited accurately. RAG grounds every answer in retrieved document content, reducing hallucination and enabling source attribution. Fine-tuning would bake facts into model weights where they cannot be easily updated or cited.

**Why ChromaDB?**
ChromaDB runs entirely locally with no cloud dependency, making it ideal for development and for handling sensitive insurance documents that should not leave the local environment. It supports cosine similarity search with HNSW indexing for fast retrieval at scale.

**Why chunk size 500 with 50 overlap?**
Insurance documents use dense, section-based language. A 500 token chunk captures enough context for a complete policy clause while the 50 token overlap preserves continuity across section boundaries. This was validated by testing retrieval accuracy on coverage-specific questions.

## What I Learned

Building this project gave me hands-on experience with the full RAG pipeline lifecycle including a real debugging scenario where the agent initially failed to retrieve collision deductible information. Increasing the retrieval chunk count from 3 to 5 resolved the gap, demonstrating how retrieval parameters directly impact answer quality in production systems.
