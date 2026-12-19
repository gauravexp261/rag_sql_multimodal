"""STEP 2 - ask questions (fast, run as many times as you want).

Run:  uv run python ask.py
"""
import pickle
import re

from langchain_community.document_compressors import FlashrankRerank
from langchain_community.retrievers import BM25Retriever
from langchain_core.prompts import ChatPromptTemplate
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient

from config import ROLE_COLLECTIONS, SQL_ALLOWED_ROLES
from custom_contextual_compression import CustomContextualCompressionRetriever
from hybrid import MyEnsembleRetriever
from models import embeddings, llm
from sql_rag import sql_rag_chain, needs_sql, CANT_ANSWER

client = QdrantClient(path="./Qdrant_db")   # match your real folder name (it shows as Qdrant_db)


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def build_retrievers():
    """One search engine per collection: Qdrant + BM25 -> hybrid -> reranker."""
    with open("docs_by_collection.pkl", "rb") as f:
        docs_by_collection = pickle.load(f)

    compressor = FlashrankRerank(model="ms-marco-MiniLM-L-12-v2", top_n=5)
    retrievers = {}

    for name, docs in docs_by_collection.items():
        if not docs:
            print(f"skipping {name}: no documents")
            continue

        store = QdrantVectorStore(client=client, collection_name=name, embedding=embeddings)
        qdrant_retriever = store.as_retriever(search_type="similarity", search_kwargs={"k": 10})
        bm25_retriever = BM25Retriever.from_documents(docs, k=10, preprocess_func=tokenize)

        hybrid = MyEnsembleRetriever(
            retrievers=[qdrant_retriever, bm25_retriever],
            weights=[0.8, 0.2],
            rrf_k=60,
            top_n=10,
        )
        retrievers[name] = CustomContextualCompressionRetriever(
            base_retriever=hybrid,
            base_compressor=compressor,
        )
        print(f"retriever ready: {name}")
    return retrievers


PROMPT = ChatPromptTemplate.from_template("""
Answer the question using ONLY the information provided in the context.

Instructions:
1. Start with a clear, direct answer to the question.
2. Explain the topic thoroughly, as if teaching someone learning it for the first time.
3. Explain important concepts, terminology, mechanisms, and techniques in the context.
4. Explain WHY and HOW wherever the context provides enough information.
5. Use examples, comparisons, numbers, and practical applications found in the context.
6. Organise the answer with headings, bullet points, and numbered steps.
7. Preserve important technical details. Do not oversimplify.
8. Cite page numbers like (p. 5) wherever available in the context.
9. Do not introduce external knowledge, assumptions, or fabricated examples.
10. If the context does not contain enough information, say "I don't know".

Context:
{context}

Question:
{question}

Detailed answer:
""")


# ---------- document RAG ----------
def answer(question, role, retrievers, collection=None):
    allowed = ROLE_COLLECTIONS.get(role, [])

    if collection is not None:
        if collection not in allowed:
            return {
                "answer": "You don't have access to that collection.",
                "sources": [],
            }
        allowed = [collection]          # narrow, never widen

    print(f"Role '{role}' will search: {allowed}")
    
    all_docs = []
    for name in allowed:
        if name in retrievers:
            all_docs.extend(retrievers[name].invoke(question))
    # RBAC filter: keep only chunks whose metadata allows this role
    all_docs = [d for d in all_docs if role in d.metadata.get("access_roles", [])]

    all_docs = sorted(
        all_docs,
        key=lambda d: d.metadata.get("relevance_score", 0),
        reverse=True,
    )[:3]

    if not all_docs:
        return {
            "answer": "I couldn't find anything relevant in the documents you have access to.",
            "sources": [],
        }

    context = "\n\n".join(
        f"[{doc.metadata.get('source_document')}, "
        f"p. {doc.metadata.get('page_number', '-')}]\n{doc.page_content}"
        for doc in all_docs
    )

    response = (PROMPT | llm).invoke({"context": context, "question": question})

    sources = [
        {
            "source_document": doc.metadata.get("source_document"),
            "section_title": doc.metadata.get("section_title"),
            "collection": doc.metadata.get("collection"),
            "chunk_type": doc.metadata.get("chunk_type"),
            "page_number": doc.metadata.get("page_number"),
            "preview": doc.page_content.replace("\n", " "),
        }
        for doc in all_docs
    ]
    return {"answer": response.content, "sources": sources}


# ---------- router: SQL database or document PDFs ----------
def route_question(question: str, role: str) -> str:
    """Return 'sql', 'sql_denied' or 'docs'."""
    if not needs_sql(question):
        return "docs"
    if role in SQL_ALLOWED_ROLES:
        return "sql"
    return "sql_denied"


# ---------- one function for everything ----------
def ask_medibot(question, role, retrievers, collection=None):
    route = route_question(question, role)
    print(f"-> route: {route}")

    # Route 1: about database records, but this role can't use SQL
    if route == "sql_denied":
        return {
            "answer": f"Sorry, your role ({role}) doesn't have access to the database.",
            "sources": [],
            "retrieval_type": "blocked",
        }

    # Route 2: SQL database
    if route == "sql":
        result = sql_rag_chain(question)
        if result["answer"] != CANT_ANSWER:
            return {
                "answer": result["answer"],
                "sources": [{"source_document": "SQL database",
                             "sql_query": result["sql"]}],
                "retrieval_type": "sql_rag",
            }
        print("-> SQL could not answer, falling back to document RAG")

    # Route 3: PDFs / documents (collection filtering happens inside answer())
    print("-> using document RAG")
    result = answer(question, role, retrievers, collection)
    return {
        "answer": result["answer"],
        "sources": result["sources"],
        "retrieval_type": "hybrid_rag",
    }


# ---- change these two to test ----
ROLE = "nurse"
QUESTION = "Where is parking allocated for each grade of staff?"

if __name__ == "__main__":
    try:
        retrievers = build_retrievers()
        response = ask_medibot(QUESTION, ROLE, retrievers,'equipment')

        print("\nAnswer:")
        print(response["answer"])

        print("\nRetrieval Type:")
        print(response["retrieval_type"])

        print("\nSources:")
        for source in response["sources"]:
            print(source)
    finally:
        client.close()