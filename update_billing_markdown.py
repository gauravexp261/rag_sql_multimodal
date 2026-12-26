import pickle
from pathlib import Path

from ingest import load_file, DOCS_PICKLE
from models import embeddings

from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient


# STEP 1: Load existing pickle
with open(DOCS_PICKLE, "rb") as f:
    docs_by_collection = pickle.load(f)


# STEP 2: Process Markdown
path = Path("data/billing/claim_submission_guide.md")

new_docs = load_file(path, "billing")

print("New Markdown chunks:", len(new_docs))

for doc in new_docs[:5]:
    print(doc.metadata["section_title"])


# STEP 3: Update pickle
docs_by_collection["billing"] = [
    doc for doc in docs_by_collection["billing"]
    if doc.metadata.get("source_document") != path.name
]

docs_by_collection["billing"].extend(new_docs)

with open(DOCS_PICKLE, "wb") as f:
    pickle.dump(docs_by_collection, f)

print("Updated billing pickle")


# STEP 4: Add embeddings to existing Qdrant collection
client = QdrantClient(path="./Qdrant_db")

store = QdrantVectorStore(
    client=client,
    collection_name="billing",
    embedding=embeddings
)

store.add_documents(new_docs)

print("Markdown chunks added to billing collection")

client.close()