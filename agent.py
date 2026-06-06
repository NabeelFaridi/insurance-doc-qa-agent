import chromadb
from anthropic import Anthropic
from dotenv import load_dotenv

load_dotenv()

client = Anthropic()
chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_or_create_collection(
    name="documents",
    metadata={"hnsw:space": "cosine"}
)

def retrieve_chunks(query: str, n_results: int = 5) -> tuple[list[str], list[str]]:
    results = collection.query(
        query_texts=[query],
        n_results=n_results
    )
    documents = results["documents"][0]
    sources = [m["source"] for m in results["metadatas"][0]]
    return documents, sources

def answer_question(question: str) -> str:
    chunks, sources = retrieve_chunks(question)

    context_parts = []
    for chunk, source in zip(chunks, sources):
        context_parts.append(f"[Source: {source}]\n{chunk}")
    context = "\n\n---\n\n".join(context_parts)

    response = client.messages.create(
        model="claude-haiku-4-5",
        max_tokens=1024,
        system="""You are a helpful insurance policy assistant for SkyShield Insurance Group.
Answer questions based only on the provided policy document context.
Each context block is labeled with its source document in brackets.
Always mention which document your answer comes from.
If the answer spans multiple documents, clearly distinguish between them.
If the answer is not found in the context, say so clearly rather than guessing.""",
        messages=[
            {
                "role": "user",
                "content": f"""Use the following policy document excerpts to answer the question.

Context:
{context}

Question: {question}"""
            }
        ]
    )
    return response.content[0].text

def list_documents() -> list[str]:
    existing = collection.get()
    sources = set()
    for metadata in existing["metadatas"]:
        sources.add(metadata["source"])
    return list(sources)

def main():
    docs = list_documents()
    print("SkyShield Document Q&A Agent")
    print(f"Loaded documents: {', '.join(docs)}")
    print("Type your question or 'quit' to exit\n")

    while True:
        question = input("You: ").strip()

        if question.lower() in ["quit", "exit", "q"]:
            print("Goodbye.")
            break

        if not question:
            continue

        print("\nAgent: ", end="")
        answer = answer_question(question)
        print(answer)
        print()

if __name__ == "__main__":
    main()