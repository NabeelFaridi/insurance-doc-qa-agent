import streamlit as st
import chromadb
from anthropic import Anthropic
from dotenv import load_dotenv

load_dotenv()

client = Anthropic()

@st.cache_resource
def get_collection():
    chroma_client = chromadb.PersistentClient(path="./chroma_db")
    return chroma_client.get_or_create_collection(
        name="documents",
        metadata={"hnsw:space": "cosine"}
    )

collection = get_collection()

st.set_page_config(
    page_title="SkyShield Document Q&A",
    page_icon="🛡️",
    layout="wide"
)

st.title("SkyShield Insurance Document Q&A")
st.caption("Ask questions across all ingested policy documents")

with st.sidebar:
    st.header("Ingested Documents")
    existing = collection.get()
    sources = set()
    for metadata in existing["metadatas"]:
        sources.add(metadata["source"])

    if sources:
        for source in sorted(sources):
            chunks = collection.get(where={"source": source})
            st.markdown(f"**{source}**")
            st.caption(f"{len(chunks['ids'])} chunks")
    else:
        st.info("No documents ingested yet. Run: py ingest.py data/your_file.pdf")

    st.divider()
    st.markdown("**To add a new document:**")
    st.code("py ingest.py data/your_file.pdf")

def retrieve_chunks(query: str, n_results: int = 5):
    results = collection.query(
        query_texts=[query],
        n_results=n_results
    )
    documents = results["documents"][0]
    sources = [m["source"] for m in results["metadatas"][0]]
    return documents, sources

def answer_question(question: str, history: list) -> str:
    chunks, sources = retrieve_chunks(question)

    context_parts = []
    for chunk, source in zip(chunks, sources):
        context_parts.append(f"[Source: {source}]\n{chunk}")
    context = "\n\n---\n\n".join(context_parts)

    messages = []
    for msg in history:
        messages.append({"role": msg["role"], "content": msg["content"]})

    messages.append({
        "role": "user",
        "content": f"""Use the following policy document excerpts to answer the question.

Context:
{context}

Question: {question}"""
    })

    response = client.messages.create(
        model="claude-haiku-4-5",
        max_tokens=1024,
        system="""You are a helpful insurance policy assistant for SkyShield Insurance Group.
Answer questions based only on the provided policy document context.
Each context block is labeled with its source document in brackets.
Always mention which document your answer comes from.
If the answer spans multiple documents, clearly distinguish between them.
If the answer is not found in the context, say so clearly rather than guessing.""",
        messages=messages
    )
    return response.content[0].text

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Ask a question about your policy documents..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching documents..."):
            history = st.session_state.messages[:-1]
            answer = answer_question(prompt, history)
        st.markdown(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})

if st.session_state.messages:
    if st.button("Clear conversation"):
        st.session_state.messages = []
        st.rerun()