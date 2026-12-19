"""Ask questions. The chosen collection decides the source:
a document collection (PDFs), "sql" (database), or None -> "I don't know".

Run:  uv run python ask.py
"""
from langchain_core.prompts import ChatPromptTemplate

from config import COLLECTION_ACCESS, SQL, SQL_ALLOWED_ROLES
from models import llm
from retrievers import build_retrievers, collections_to_search, close_client
from sql_rag import sql_rag_chain

TOP_K_CHUNKS = 5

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


def available_collections(role: str) -> list[str]:
    """Everything this role may pick, including 'sql' if allowed."""
    return [c for c, roles in COLLECTION_ACCESS.items() if role in roles]


def _reply(answer_text, sources=None, kind="hybrid_rag"):
    """One shape for every return value."""
    return {"answer": answer_text, "sources": sources or [], "retrieval_type": kind}


# ---------- document RAG ----------
def answer(question, role, retrievers, collection):
    names = collections_to_search(role, collection)
    if not names:
        return _reply("You don't have access to that collection.", kind="blocked")

    print(f"Role '{role}' will search: {names}")

    all_docs = []
    for name in names:
        if name in retrievers:
            all_docs.extend(retrievers[name].invoke(question))

    # second safety layer: chunk-level access
    all_docs = [d for d in all_docs if role in d.metadata.get("access_roles", [])]
    all_docs = sorted(
        all_docs,
        key=lambda d: d.metadata.get("relevance_score", 0),
        reverse=True,
    )[:TOP_K_CHUNKS]

    if not all_docs:
        return _reply("I couldn't find anything relevant in the documents you have access to.")

    context = "\n\n".join(
        f"[{d.metadata.get('source_document')}, p. {d.metadata.get('page_number', '-')}]\n"
        f"{d.page_content}"
        for d in all_docs
    )

    response = (PROMPT | llm).invoke({"context": context, "question": question})

    sources = [
        {
            "source_document": d.metadata.get("source_document"),
            "section_title": d.metadata.get("section_title"),
            "collection": d.metadata.get("collection"),
            "chunk_type": d.metadata.get("chunk_type"),
            "page_number": d.metadata.get("page_number"),
            "preview": d.page_content.replace("\n", " "),
        }
        for d in all_docs
    ]
    return _reply(response.content, sources)


# ---------- one function for everything ----------
def ask_medibot(question, role, retrievers, collections=None):
    if isinstance(collections, str):
        collections = [collections]
    if not collections:
        return _reply("I don't know", kind="blocked")

    denied = [c for c in collections if c not in available_collections(role)]
    if denied:
        return _reply(f"Sorry, your role ({role}) doesn't have access to {denied}.",
                      kind="blocked")

    # the database can't be mixed with documents
    if SQL in collections:
        if len(collections) > 1:
            return _reply("Pick either the SQL database or document collections, not both.",
                          kind="blocked")
        result = sql_rag_chain(question)
        return _reply(result["answer"],
                      [{"source_document": "SQL database", "sql_query": result["sql"]}],
                      kind="sql_rag")

    return answer(question, role, retrievers, collections)


# ---- change these to test ----
ROLE = "admin"
COLLECTION = None        # None -> "I don't know", a collection name, or "sql"
QUESTION = "tell me leave policy"

if __name__ == "__main__":
    try:
        if COLLECTION is None or COLLECTION == SQL:
            retrievers = {}
        else:
            retrievers = build_retrievers(collections_to_search(ROLE, COLLECTION))
        response = ask_medibot(QUESTION, ROLE, retrievers, COLLECTION)

        print("\nAnswer:")
        print(response["answer"])
        print("\nSources:")
        for s in response["sources"]:
            print(s)
    finally:
        close_client()