"""Builds the search engines (Qdrant + BM25 -> hybrid -> reranker), one per collection."""
import pickle
import re

from langchain_community.document_compressors import FlashrankRerank
from langchain_community.retrievers import BM25Retriever
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient

from config import ROLE_COLLECTIONS
from custom_contextual_compression import CustomContextualCompressionRetriever
from hybrid import MyEnsembleRetriever
from models import embeddings

client = QdrantClient(path="./Qdrant_db")


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def collections_to_search(role, collection=None):
    """Role decides what is allowed. A choice can only narrow that list."""
    allowed = ROLE_COLLECTIONS.get(role, [])
    if collection is None:
        return list(allowed)

    wanted = [collection] if isinstance(collection, str) else list(collection)
    if not wanted or any(c not in allowed for c in wanted):
        return []          # any disallowed pick denies the whole request
    return wanted


def build_retrievers(names):
    """Build retrievers only for the collections in `names`."""
    if not names:
        return {}

    with open("docs_by_collection.pkl", "rb") as f:
        docs_by_collection = pickle.load(f)

    compressor = FlashrankRerank(model="ms-marco-MiniLM-L-12-v2", top_n=5)
    retrievers = {}

    for name in names:
        docs = docs_by_collection.get(name)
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


def close_client():
    client.close()