import os
import chromadb
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from dotenv import load_dotenv

load_dotenv()

chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_or_create_collection(
    name="documents",
    metadata={"hnsw:space": "cosine"}
)

def extract_text_from_pdf(pdf_path: str) -> str:
    reader = PdfReader(pdf_path)
    text = ""
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"
    return text

def chunk_text(text: str) -> list[str]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n\n", "\n", ".", " "]
    )
    return splitter.split_text(text)

def get_ingested_documents() -> list[str]:
    existing = collection.get()
    sources = set()
    for metadata in existing["metadatas"]:
        sources.add(metadata["source"])
    return list(sources)

def ingest_pdf(pdf_path: str, force: bool = False):
    source_name = os.path.basename(pdf_path)
    
    ingested = get_ingested_documents()
    if source_name in ingested and not force:
        print(f"Skipping {source_name}, already ingested. Use force=True to re-ingest.")
        return

    existing = collection.get(where={"source": source_name})
    if existing["ids"]:
        print(f"Removing existing chunks for {source_name}...")
        collection.delete(where={"source": source_name})

    print(f"Extracting text from {source_name}...")
    text = extract_text_from_pdf(pdf_path)

    print(f"Chunking text...")
    chunks = chunk_text(text)
    print(f"Created {len(chunks)} chunks")

    print(f"Storing chunks...")
    collection.add(
        documents=chunks,
        ids=[f"{source_name}_chunk_{i}" for i in range(len(chunks))],
        metadatas=[{"source": source_name} for _ in chunks]
    )
    print(f"Done. {source_name} ingested successfully.\n")

def ingest_folder(folder_path: str):
    pdf_files = [f for f in os.listdir(folder_path) if f.endswith(".pdf")]
    if not pdf_files:
        print("No PDF files found in folder.")
        return
    print(f"Found {len(pdf_files)} PDF(s): {', '.join(pdf_files)}\n")
    for pdf_file in pdf_files:
        ingest_pdf(os.path.join(folder_path, pdf_file))

def list_documents():
    docs = get_ingested_documents()
    if not docs:
        print("No documents ingested yet.")
    else:
        print(f"Ingested documents ({len(docs)}):")
        for doc in docs:
            count = collection.get(where={"source": doc})
            print(f"  {doc} ({len(count['ids'])} chunks)")

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage:")
        print("  py ingest.py <path_to_pdf>        ingest a single PDF")
        print("  py ingest.py --folder <folder>     ingest all PDFs in a folder")
        print("  py ingest.py --list                list all ingested documents")
    elif sys.argv[1] == "--list":
        list_documents()
    elif sys.argv[1] == "--folder":
        if len(sys.argv) < 3:
            print("Please provide a folder path.")
        else:
            ingest_folder(sys.argv[2])
    else:
        ingest_pdf(sys.argv[1])