"""STEP 2 - ask questions (fast, run as many times as you want).

Run:  uv run python ask.py
"""
"""STEP 2 - ask questions.   Run:  uv run python ask.py"""
from langchain_core.prompts import ChatPromptTemplate

from config import SQL_ALLOWED_ROLES
from models import llm
from retrievers import build_retrievers, collections_to_search, close_client
from sql_rag import sql_rag_chain, needs_sql, CANT_ANSWER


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
    names = collections_to_search(role, collection)
    if not names:
        return {"answer": "You don't have access to that collection.", "sources": []}      # narrow, never widen

    print(f"Role '{role}' will search: {names}")
    
    all_docs = []
    for name in names:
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
ROLE = "admin"
COLLECTION = None          # or "nursing", "billing", ...
QUESTION = "Where is parking allocated for each grade of staff?"

if __name__ == "__main__":
    try:
        names = collections_to_search(ROLE, COLLECTION)
        retrievers = build_retrievers(names)
        response = ask_medibot(QUESTION, ROLE, retrievers, COLLECTION)

        print("\nAnswer:")
        print(response["answer"])
        print("\nRetrieval Type:", response["retrieval_type"])
        print("\nSources:")
        for source in response["sources"]:
            print(source)
    finally:
        close_client()